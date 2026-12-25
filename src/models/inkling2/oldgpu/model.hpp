// src/models/inkling2/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, every
// layer on the main card, routed experts on it, on a helper card if there is one, and in RAM; one conversation.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/inkling2/oldgpu/stage.hpp"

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
    int next_rows(int64_t left) const override;
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return true; }
    bool logits(int row, std::vector<float>& out) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    uint64_t weights_in_file() const override { return stage_->experts().in_file_bytes(); }
    model::ModelSession::ExpertCounts expert_counts() const override { return {stage_->experts().hits(), stage_->experts().lookups()}; }
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override { return {{stage_->device(), stage_->kv_bytes()}}; }
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    static constexpr int kChunk = 4096;   ///< a prompt's rows at a time

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = kChunk;
    std::unique_ptr<Stage> stage_;
    int64_t pos_ = 0;
    int last_rows_ = 0;
    bool long_read_ = false;   ///< the prompt read under way has the prompt arithmetic, for all its rows
    std::string err_;
};

}  // namespace basalt::models::inkling2::oldgpu
