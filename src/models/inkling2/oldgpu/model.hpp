// src/models/inkling2/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, the
// layers on the main card or divided between two (gpu-mode split), routed experts on their layers' card, on a helper card
// if there is one (gpu-mode peer), and in RAM; one conversation.
//
// A split's second card works behind the first. A prompt feed over 512 tokens goes in two parts, so that each card has one
// of them while the other card has the other: with the cut inside the core a part changes cards five times.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/inkling2/oldgpu/stage.hpp"
#include "oldgpu/second_stage.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2::oldgpu {

class Model final : public model::LoadedModel, private model::Conversation {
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
    void reading(int64_t tokens) override { long_read_ = tokens > Stage::kFewRows; }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return !second_ || second_->settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    uint64_t weights_in_file() const override { return weight_places().experts_file; }
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    static constexpr int kChunk = 4096;   ///< a prompt's rows at a time
    static constexpr int kParts = 2;      ///< of a feed, side by side in the chunk's buffers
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
    std::string err_;
};

}  // namespace basalt::models::inkling2::oldgpu
