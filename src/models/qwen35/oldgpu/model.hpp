// src/models/qwen35/oldgpu/model.hpp - the dense model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of layers per card, the pack's drafter (a DFlash 2 block drafter, or else the one layer in the last stage), and the
// one conversation they hold. The routed-expert variant (qwen35moe, Qwen3.6-35B-A3B) is the same model with the experts'
// tier in its stages: one card, a helper card that holds and computes experts, or the layers divided between two cards
// (oldgpu/lay.hpp), and a K/V that grows with the conversation.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "model/conversation_slots.hpp"
#include "models/qwen35/oldgpu/stage.hpp"
#include "models/qwen35/oldgpu/windows.hpp"
#include "oldgpu/side_ways.hpp"
#include "oldgpu/behind.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/dflash2.hpp"
#include "oldgpu/row_inputs.hpp"
#include "oldgpu/picture_positions.hpp"
#include "oldgpu/pictures.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen35::oldgpu {

class Model final : public model::LoadedModel, private model::Conversation, private model::ConversationSlots {
public:
    static constexpr int kMostChats = 8;   ///< conversations side by side (--max-running)
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// The experts' places that prompt chunks over Dense::kPiece tokens borrow for their buffers, over the cards; 0 where such
    /// chunks have memory of their own (every expert fits beside it, or the places are too few).
    int64_t lent_places() const {
        int64_t n = 0;
        for (const auto& s : stages_) n += s->lends() ? s->experts().lendable() : 0;
        return n;
    }
    /// The routed-expert variant's part of a pack whose tensors and geometry `pack` has: where its experts lie, and the pack
    /// mapped for them (model_experts.cpp).
    static bool open_experts(const std::string& path, Pack& pack, platform::MappedFile& map, std::string& err);

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    int checkpoint_rows() const override { return kLongChunk; }
    static_assert(basalt::oldgpu::attention::kFewRows == model::Conversation::kExactRows, "exact and rounded part where the kernels do");
    void reading(int64_t tokens, bool rounded) override { how_ = rounded ? Stage::Rows::long_prompt : Stage::Rows::prompt, read_to_ = pos_ + tokens; }
    void stop_when(std::function<bool()> stop) override {
        for (const auto& s : stages_) s->stop_when(stop);
    }
    void no_logits() override { no_logits_ = true; }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return !split() || behind_.settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    bool likeliest(int row, int32_t& token) override;
    int window_rows() const override { return window_; }
    int lookup_rows() const override { return lookup_; }
    /// From 9 rows on a window costs nearly what 16 do (window_shape()): above the drafter's widths only the full one is worth offering.
    int every_window_to() const override { return lookup_ > window_ ? window_ : 0; }
    int window_shape(double* check, double* rest, int n) const override;
    bool keep(int64_t position) override;
    bool drafts() const override { return window_ > 1; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override;
    void restored_head(const uint8_t* head) override;
    std::string state_form() const override { return vision_ ? "pictures" : std::string(); }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return end_region() && cell_copies_.run(pieces, to_host); }
    bool takes_pictures() const override { return vision_; }
    /// The server names the pad token itself; a picture's cells never read their token's embedding, so any id serves.
    int32_t picture_token() const override { return 0; }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    bool reads_patches() const override { return pictures_.opened(); }
    bool encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void pictures_done() override { (void) end_region(); }
    void pictures(std::span<const model::PrefillImageSpan> spans) override { spans_ = spans; }
    bool hold(int64_t positions) override { return hold_kv(positions, false); }
    bool refused() const override { return refused_; }
    /// With several conversations the calls above reach the one select() named last; by default one conversation at a time.
    bool select(int slot) override;
    /// One written token of each active conversation in one pass over the weights on one card; 0 on two cards (timesliced).
    int slots_rows() const override { return stages_.size() <= 1 ? kMostChats : 0; }
    /// Written tokens of distinct conversations in one pass (one row each, distinct slots); false with error().
    bool feed_slots(std::span<const model::SlotRows> rows) override;
    void trim(int64_t positions) override;
    double off_card_expert_share() const override { return basalt::oldgpu::off_card_expert_share(stages_); }
    uint64_t weights_in_file() const override { return weight_places().experts_file; }
    model::ModelSession::ExpertCounts expert_counts() const override { return basalt::oldgpu::expert_counts(stages_); }
    std::vector<model::ModelSession::CardExperts> card_experts() const override { return basalt::oldgpu::card_experts(stages_); }
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    /// A prompt's rows at a time; the longer where MLPs stream to the card, once a chunk, and where a layer's experts do.
    static constexpr int kChunk = 512, kLongChunk = 2048;
    // --row-inputs auto is oldgpu::own_row_inputs(): int16 passed this model's accuracy run (docs/oldgpu/TECHNIQUES.md, 46); int8 passed
    // on chats and failed at depth (first choice -0.34 points after 16,000 tokens).
    static_assert(kCopies >= Stage::kWindow);

    bool split() const { return stages_.size() > 1; }
    Stage& last() const { return *stages_.back(); }
    /// The cards' layers for this request, first_[i] to first_[i + 1].
    bool place(const model::LoadRequest& req, std::vector<Stage::Setup>& setups);
    /// The same for the routed-expert variant: one card, a helper card or a split (model_experts.cpp).
    bool lay_experts(const model::LoadRequest& req, std::vector<Stage::Setup>& setups);
    /// Room in every stage's caches for the first `positions` positions, before anything of a feed is computed (oldgpu/staged.hpp).
    bool hold_kv(int64_t positions, bool give_back) {
        return basalt::oldgpu::hold_kv(stages_, positions, give_back, [this] { return settle(); }, refused_, err_);
    }
    /// A prompt's rows at a time; the longer where MLPs stream to the card, once a chunk, and where a layer's experts do.
    static constexpr int kChunk = 512, kLongChunk = 2048;
    static constexpr int kLookup = 16;   ///< a window of copies where the few-row kernel runs: the rows it takes in one pass, exact rows as every window
    /// --row-inputs auto. int8 passed on chats and failed at depth (first choice -0.34 points after 16,000 tokens); int16 has no gate yet.
    static constexpr std::string_view kRowInputs = "fp32";
    static_assert(kLookup >= Stage::kWindow);

    /// One conversation's metadata: saved when another slot runs and put back by select().
    struct Chat {
        int64_t pos = 0, read_to = 0, written = 0, fed_pos = 0;
        int fed_rows = 0;
        bool refused = false, no_logits = false, fed_prompt = false, draft_told = false;
        bool unread[2] = {false, false};
        Stage::Rows how = Stage::Rows::prompt;
        int32_t window_tokens[kLookup] = {}, best[kLookup] = {};
    };
    /// The tokens' embeddings.
    bool embed(const int32_t* tokens, int n, float* out);
    /// The pack's block drafter beside the stage with the head (null: as open() would take it, for its size).
    basalt::oldgpu::Dflash2::Setup drafter(const Stage* last);
    /// What the block drafter takes from a stage's layers; from the first of two cards by way of `slot`.
    Stage::Tap taps(const Stage& s, Stage::Rows how, int slot);
    /// The block drafter's slot for a forward whose rows cross, or would cross, in `rows`: one for each of the exchange's
    /// buffers, so that a slot is free when its buffer is.
    int slot(const float* rows) const { return rows == crossing_ ? 0 : 1; }
    /// The last stage over the rows at `in`, which join the block drafter's context.
    bool last_part(const float* in, int rows, int64_t pos, Stage::Rows how, std::string& err);
    /// The last stage over a prompt's rows at `in`; with the one-layer drafter their embeddings lie behind them.
    bool read(const float* in, int rows, int64_t pos, std::string& err);
    /// Fills the one-layer drafter's cells below position(), where `token` is.
    bool catch_up(int32_t token);
    /// --side-queues: on, off, or auto; `told` gets auto's start lines. auto, where every expert is on a card: rows are written
    /// each way at the start and the faster is taken. auto with experts in RAM: the ways take turns on the replies' own
    /// tokens (oldgpu::SideSteps), from feed().
    bool choose_queues(const std::string& setting, std::vector<std::string>& told);

    // Pictures (--vision). A picture's rows stand in for the embeddings of its cells, and its cells turn by time, height
    // and width (oldgpu/picture_positions.hpp, Qwen3-VL's rule): the kernels read a cell's angles at the cell's row of each
    // stage's table, so from the conversation's first picture on the rows hold those angles (pair i by the axis the model's
    // geometry gives it), and every kernel is the one a text runs. The pattern is the Qwen4 runtime's.
    using Picture = basalt::oldgpu::Picture;
    static constexpr int kMostPictures = basalt::oldgpu::kMostPictures;
    static constexpr int64_t kTableStep = 4096;   ///< cells the angles are made ahead of a conversation with pictures
    static constexpr uint64_t kSpare = 256ull << 20;   ///< free memory the encoder leaves the driver when it takes its room there
    bool open_pictures(const std::string& path);
    /// The encoder's work is over: its room is the card's or the cache's again. False when cells did not come back.
    bool end_region();
    bool encode_canvas(const std::vector<float>& patches, vision::Size canvas, std::vector<float>& rows);
    /// The pictures of a feed of `n` tokens from `from` on join the conversation; what stood from there on is gone.
    bool note_pictures(int64_t from, int n, bool prompt);
    void drop_pictures(int64_t from) { std::erase_if(pics_, [&](const Picture& q) { return q.start >= from; }); }
    /// The row that stands at `cell` in place of its token's embedding; null for a text cell.
    const float* picture_row(int64_t cell) const;
    /// The stages' angles below `to` are those of the conversation's pictures.
    bool place_rows(int64_t to);
    size_t pictures_head() const { return vision_ ? basalt::oldgpu::kPicturesHead : 0; }

    bool vision_ = false;
    std::vector<int32_t> text_ids_;      ///< a chunk's tokens, any token of the vocabulary at a picture's cells
    basalt::oldgpu::PatchPictures pictures_;
    std::vector<Picture> pics_;          ///< the conversation's, by position
    std::span<const model::PrefillImageSpan> spans_;   ///< of the read under way
    std::vector<Picture> table_pics_;    ///< the pictures the stages' angles are placed for
    int64_t good_to_ = 0;                ///< the angles below this are those of table_pics_
    int64_t dirty_to_ = 0;               ///< the angles from this on are a text's
    std::vector<float> turn_rows_;
    std::string lost_;                   ///< why the conversation's cells are gone, if they are

    Pack pack_;
    platform::MappedFile map_;           ///< the pack, where the experts are read from
    model::ModelDesc desc_;
    int64_t context_ = 0;
    int window_ = 1, lookup_ = 1, chunk_ = kChunk;   ///< a drafted window's rows, a copied one's, a prompt chunk's
    bool half_cores_ = false;            ///< every card has FP16 tensor cores
    basalt::oldgpu::RowCards cards_;     ///< what the run's cards give rounded rows (--row-inputs)
    basalt::oldgpu::RowFile row_file_;   ///< the file's rounded matrices by class of type (--row-inputs auto)
    const char* rows_why_ = "";          ///< why the written rows have their form, for the start's line
    bool mtp_ = false;                   ///< the one-layer drafter drafts
    dense::BlockDrafter block_;          ///< the block drafter's shape, when that one drafts
    int block_ff_ = 0;                   ///< its MLPs' width
    std::vector<std::unique_ptr<Stage>> stages_;
    std::unique_ptr<basalt::oldgpu::Dflash2> drafter_;
    basalt::oldgpu::SideSteps side_;     ///< --side-queues auto with experts in RAM: the trial of the two ways
    bool beside_one_ = false, beside_few_ = false;   ///< the stages' ways for single rows and for windows, while the trial runs
    bool few_rows_ = false;   ///< every card checks a window by q8_few_kernel: window_shape() is that kernel's
    basalt::oldgpu::Behind behind_;      ///< the last stage on a prompt's chunks, of a split
    const float* crossing_ = nullptr;    ///< the first of its buffers
    float* rows_h_ = nullptr;            ///< page-locked: a chunk's embeddings
    std::vector<float> few_h_;           ///< the one-layer drafter's
    int64_t pos_ = 0;
    int64_t read_to_ = 0;                ///< where the prompt read under way ends: its K/V room is asked for once
    int64_t written_ = 0;                ///< tokens decoded since the last prompt
    bool refused_ = false;               ///< the last hold_kv() lacked only room
    bool draft_told_ = false;            ///< an invalid number in the drafter has been logged
    bool int8_kv_ = false;               ///< --kv int8
    const char* kv_name() const { return int8_kv_ ? "int8" : "fp16"; }
    bool auto_split_ = false;            ///< --gpu-mode auto divided the layers because the plan gave every expert a place
    Stage::Rows how_ = Stage::Rows::prompt;   ///< the prompt being read, by its length alone
    int64_t fed_pos_ = 0;                ///< of the last feed()
    bool no_logits_ = false;             ///< of the next prompt feed()
    bool unread_[2] = {};                ///< by slot(): logits() is asked of none of the rows that crossed there
    int fed_rows_ = 0;
    bool fed_prompt_ = false;
    int32_t window_tokens_[kCopies] = {}, best_[kCopies] = {};
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back
    std::vector<Chat> chats_;            ///< by slot with several conversations (empty for one)
    std::vector<std::unique_ptr<model::Conversation>> slots_;   ///< the view of each slot
    int chat_ = 0;                       ///< the slot whose fields are in the members above
    /// Of the last feed, the row of the last forward that is each slot's: -2 none, -1 its own feed's rows 0.., or the
    /// first row of a fused feed; empty without several conversations.
    static constexpr int kNoLogitsRow = -2;
    std::vector<int> slot_row_;
    bool fused_logged_ = false;           ///< the one start line naming the fused written pass
    std::string err_;
};

}  // namespace basalt::models::qwen35::oldgpu
