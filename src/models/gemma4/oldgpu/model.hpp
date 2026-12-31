// src/models/gemma4/oldgpu/model.hpp - Gemma 4 on cards without FP8 tensor cores: the pack mapped in host memory, a stage of
// layers a card (stage.hpp), and the conversations they hold, one or several side by side (oldgpu/staged.hpp). One card; two cards with the layers
// divided (split) or with the second card as the experts' helper (peer), chosen by oldgpu/lay.hpp.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/gemma4/oldgpu/stage.hpp"
#include "oldgpu/lay.hpp"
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

    /// The dry run: what plan() would take on each card and in RAM, from the pack's header and index alone.
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out);

    static constexpr int kChunk = 4096;   ///< a prompt's rows at a time, where the cards have the room
    static constexpr int kWindow = 16;    ///< rows a decoded feed has at most (Stage::kRingPast holds more)
    static constexpr int kMostChats = 8;  ///< conversations side by side (--max-running)

private:
    /// How the layers lie on the cards: what plan() opens and plan_memory() tells.
    struct Lay {
        Stage::Setup first, later;         ///< `later` for a split
        basalt::oldgpu::Laid laid;
        std::vector<int> devices;
    };
    /// `free`: a card's free bytes, in the order of the request's cards. False with `err` when the question failed; a
    /// model that does not fit comes back true with laid.refusal.
    static bool lay(const model::LoadRequest& req, const Pack& pack, const uint8_t* file, int64_t context, const std::vector<uint64_t>& free, Lay& out, std::string& err);
    /// The context without --max-context.
    static int64_t default_context(const Geometry& g);
    /// Sets every stage's beside() by `setting` (--side-queues: auto, on or off). auto, where every expert is on a card: a few rows are
    /// written both ways on the open model, a single row at a time and, where windows are decoded, a window at a time, and
    /// oldgpu::time_side_ways() chooses; the conversation is empty again afterwards. auto with experts in RAM: the ways take turns
    /// on the replies' tokens (Staged's try_side_ways). The lines it tells are logged by plan().
    bool choose_queues(const std::string& setting, std::vector<std::string>& told);
    void side_way(bool window, int way) override;
    void side_decided(bool window, const basalt::oldgpu::SideTrial& trial) override;
    bool beside_one_ = false, beside_few_ = false;   ///< the stages' ways for single rows and for windows

    int64_t vocab() const override { return pack_.geo.n_vocab; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    /// The rings' layout and type: a saved state of other words is read again, not taken.
    std::string state_form() const override { return "gemma4 rings of window+" + std::to_string(Stage::kRingPast) + " fp16 cells, position % cells"; }

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    std::vector<std::unique_ptr<model::Conversation>> slots_;   ///< with several conversations: each one's view of the model, which its session serves
};

}  // namespace basalt::models::gemma4::oldgpu
