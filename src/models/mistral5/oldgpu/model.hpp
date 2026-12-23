// src/models/mistral5/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of blocks per card, and the one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/mistral5/oldgpu/stage.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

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
    int feed_rows() const override { return kChunk; }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return true; }
    bool logits(std::vector<float>& out) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position; }
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    const std::string& error() const override { return err_; }

    static constexpr int kChunk = 4096;

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    std::vector<std::unique_ptr<Stage>> stages_;
    int64_t pos_ = 0;
    int last_rows_ = 0;
    std::string err_;
};

}  // namespace basalt::models::mistral5::oldgpu
