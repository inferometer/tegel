// src/models/qwen35/oldgpu/model.hpp - the dense model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of layers per card, and the one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "model/conversation_session.hpp"
#include "models/qwen35/oldgpu/stage.hpp"
#include "oldgpu/behind.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/picture_positions.hpp"
#include "oldgpu/pictures.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen35::oldgpu {

class Model final : public model::LoadedModel, private model::Conversation {
public:
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    int checkpoint_rows() const override { return kLongChunk; }
    static_assert(basalt::oldgpu::attention::kFewRows == model::Conversation::kExactRows, "exact and rounded part where the kernels do");
    void reading(int64_t, bool rounded) override { how_ = rounded ? Stage::Rows::long_prompt : Stage::Rows::prompt; }
    void stop_when(std::function<bool()> stop) override {
        for (const auto& s : stages_) s->stop_when(stop);
    }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return !split() || behind_.settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    bool likeliest(int row, int32_t& token) override;
    int window_rows() const override { return window_; }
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
    model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    /// A prompt's rows at a time; the longer where MLPs stream to the card, once a chunk.
    static constexpr int kChunk = 512, kLongChunk = 2048;

    bool split() const { return stages_.size() > 1; }
    Stage& last() const { return *stages_.back(); }
    /// The cards' layers for this request, first_[i] to first_[i + 1].
    bool place(const model::LoadRequest& req, std::vector<Stage::Setup>& setups);
    /// The tokens' embeddings.
    bool embed(const int32_t* tokens, int n, float* out);
    /// The last stage over a prompt's rows at `in`; when it drafts, their embeddings lie behind them.
    bool read(const float* in, int rows, int64_t pos, std::string& err);
    /// Fills the drafter's cells below position(), where `token` is.
    bool catch_up(int32_t token);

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
    model::ModelDesc desc_;
    int64_t context_ = 0;
    int window_ = 1, chunk_ = kChunk;
    std::vector<std::unique_ptr<Stage>> stages_;
    basalt::oldgpu::Behind behind_;      ///< the last stage on a prompt's chunks, of a split
    float* rows_h_ = nullptr;            ///< page-locked: a chunk's embeddings
    std::vector<float> few_h_;           ///< the drafter's
    int64_t pos_ = 0;
    Stage::Rows how_ = Stage::Rows::prompt;   ///< the prompt being read, by its length alone
    int64_t fed_pos_ = 0;                ///< of the last feed()
    int fed_rows_ = 0;
    bool fed_prompt_ = false;
    int32_t window_tokens_[Stage::kWindow] = {}, best_[Stage::kWindow] = {};
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back
    std::string err_;
};

}  // namespace basalt::models::qwen35::oldgpu
