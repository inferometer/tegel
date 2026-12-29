// src/models/lfm3/oldgpu/model.hpp - the model on one card without FP8 tensor cores, the pack's DFlash 2 drafter, and the one
// conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/lfm3/oldgpu/stage.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/dflash2.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::lfm3::oldgpu {

class Model final : public model::LoadedModel, private model::Conversation {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override { return settle() && (restored(0), true); }
    int feed_rows() const override { return chunk_; }
    void reading(int64_t, bool rounded) override { long_ = rounded; }
    void stop_when(std::function<bool()> stop) override { stage_->stop_when(stop); }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return stage_->drain(err_); }
    bool logits(int row, std::vector<float>& out) override;
    bool shortlist(int row, int n, float temperature, model::ShortList& out) override;
    int window_rows() const override { return window_; }
    int lookup_rows() const override { return lookup_; }
    bool keep(int64_t position) override;
    bool drafts() const override { return drafter_ != nullptr; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position, last_rows_ = head_rows_ = 0; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return cell_copies_.run(pieces, to_host); }
    model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<model::ModelSession::CardKv> card_kv() const override { return {{stage_->device(), stage_->kv_bytes()}}; }
    model::WeightPlaces weight_places() const override { return {}; }   // the embedding's rows are a lookup table
    const std::string& error() const override { return err_; }

    /// The logits of row `row` of the last feed() are on the card.
    bool have_head(int row);
    /// The runtime's needs with this context, and what the card has free.
    bool fits(const model::LoadRequest& req, int64_t context, bool draft, uint64_t& need, uint64_t& room);
    /// The pack's drafter beside the stage (not open yet: for its size).
    basalt::oldgpu::Dflash2::Setup drafter(const Stage::Setup& s) const;
    Stage::Setup setup(const model::LoadRequest& req, int64_t context) const;

    static constexpr int kChunk = 512;   ///< a prompt's rows at a time
    static constexpr int kDraftWindow = 2048;   ///< positions the drafter looks back: it was trained on all of them, and near ones decide

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = kChunk, window_ = 1, lookup_ = 1;   ///< a prompt chunk's rows, a drafted window's, a copied one's
    bool long_ = false;                  ///< the prompt being read takes the arithmetic of a long one
    bool quick_ = false;                 ///< so does every decoded row: sixteen of them cost twice one there, in FP32 four times
    std::unique_ptr<Stage> stage_;
    std::unique_ptr<basalt::oldgpu::Dflash2> drafter_;
    int64_t pos_ = 0;
    int last_rows_ = 0;
    int head_row_ = 0, head_rows_ = 0;   ///< the rows of the last feed() whose logits are there
    basalt::oldgpu::CellCopies cell_copies_;
    std::string err_;
};

}  // namespace basalt::models::lfm3::oldgpu
