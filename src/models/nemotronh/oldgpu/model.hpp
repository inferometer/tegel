// src/models/nemotronh/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of layers per card, and the one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/nemotronh/oldgpu/stage.hpp"
#include "oldgpu/second_stage.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotronh::oldgpu {

/// How many of the `left` tokens still to read a prompt's next chunk takes: never so many that a long prompt is left with a
/// last chunk of so few rows that it would be computed as single rows are.
constexpr int next_chunk(int64_t left, int chunk) {
    return static_cast<int>(left <= chunk ? left : std::min<int64_t>(chunk, left - Stage::kFewRows - 1));
}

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
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    int next_rows(int64_t left) const override { return next_chunk(left, chunk_); }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return !second_ || second_->settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position; }
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    static constexpr int kChunk = 4096;   ///< a prompt's rows at a time

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = kChunk;
    std::unique_ptr<Stage> first_;
    std::unique_ptr<basalt::oldgpu::SecondStage<Stage>> second_;
    std::vector<Stage*> stages_;         ///< first_ and the second card's
    int64_t pos_ = 0;
    int last_rows_ = 0;
    std::string err_;
};

}  // namespace basalt::models::nemotronh::oldgpu
