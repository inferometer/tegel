// src/models/gemma4/oldgpu/model.hpp - Gemma 4 on cards without FP8 tensor cores: the pack mapped in host memory, a stage of
// layers a card (stage.hpp), and the one conversation they hold (oldgpu/staged.hpp). One card; two cards with the layers
// divided (split) or with the second card as the experts' helper (peer), chosen by oldgpu/lay.hpp.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/gemma4/oldgpu/stage.hpp"
#include "oldgpu/staged_model.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::gemma4::oldgpu {

class Model final : public model::LoadedModel, private basalt::oldgpu::Staged<Stage> {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    static constexpr int kChunk = 4096;   ///< a prompt's rows at a time, where the cards have the room
    static constexpr int kWindow = 16;    ///< rows a decoded feed has at most (Stage::kRingPast holds 64)

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    /// The rings' layout and type: a saved state of other words is read again, not taken.
    std::string state_form() const override { return "gemma4 rings of window+" + std::to_string(Stage::kRingPast) + " fp16 cells, position % cells"; }

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
};

}  // namespace basalt::models::gemma4::oldgpu
