// src/models/qwen35/oldgpu/model.hpp - the dense model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of layers per card, the pack's drafter (a DFlash 2 block drafter, or else the one layer in the last stage), and the
// one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "model/conversation_session.hpp"
#include "models/qwen35/oldgpu/stage.hpp"
#include "oldgpu/behind.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/dflash2.hpp"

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
    int window_shape(double* check, double* rest, int n) const override;
    bool keep(int64_t position) override;
    bool drafts() const override { return window_ > 1; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override;
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return cell_copies_.run(pieces, to_host); }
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

    Pack pack_;
    model::ModelDesc desc_;
    int64_t context_ = 0;
    int window_ = 1, chunk_ = kChunk;
    bool half_cores_ = false;            ///< every card has FP16 tensor cores
    bool mtp_ = false;                   ///< the one-layer drafter drafts
    dense::BlockDrafter block_;          ///< the block drafter's shape, when that one drafts
    int block_ff_ = 0;                   ///< its MLPs' width
    std::vector<std::unique_ptr<Stage>> stages_;
    std::unique_ptr<basalt::oldgpu::Dflash2> drafter_;
    bool few_rows_ = false;   ///< every card checks a window by q8_few_kernel: window_shape() is that kernel's
    basalt::oldgpu::Behind behind_;      ///< the last stage on a prompt's chunks, of a split
    const float* crossing_ = nullptr;    ///< the first of its buffers
    float* rows_h_ = nullptr;            ///< page-locked: a chunk's embeddings
    std::vector<float> few_h_;           ///< the one-layer drafter's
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
