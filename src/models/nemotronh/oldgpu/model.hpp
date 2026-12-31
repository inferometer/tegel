// src/models/nemotronh/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of layers per card, and the one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/nemotronh/oldgpu/stage.hpp"
#include "models/nemotronh/oldgpu/windows.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/second_stage.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotronh::oldgpu {

class Model final : public model::LoadedModel, private model::Conversation {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out);

private:
    /// How the layers lie on the cards: what plan() opens and plan_memory() tells.
    struct Laid {
        std::vector<Stage::Setup> stages;       ///< one for each card
        std::vector<Stage::Need> needs;
        uint64_t head = 0;                      ///< what the output matrix's part takes on the first of two cards
        std::string why;                        ///< not empty: it does not fit
    };
    /// `free`: bytes on each card.
    static bool lay(const model::LoadRequest& req, const Pack& pack, const uint8_t* file, int64_t context, const std::vector<uint64_t>& free, Laid& out, std::string& err);
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    static_assert(Stage::kFewRows == model::Conversation::kExactRows, "exact and rounded part where the kernels do");
    void reading(int64_t, bool rounded) override { how_ = rounded ? Stage::Rows::long_prompt : Stage::Rows::prompt; }
    void stop_when(std::function<bool()> stop) override {
        for (Stage* s : stages_) s->stop_when(stop);
    }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return !second_ || second_->settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    bool shortlist(int row, int n, float temperature, model::ShortList& out) override;
    int window_rows() const override { return windows_.drafted; }
    int lookup_rows() const override { return windows_.copies; }
    bool keep(int64_t position) override;
    double off_card_expert_share() const override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position, decoded_ = 0; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return cell_copies_.run(pieces, to_host); }
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    static constexpr int kChunk = 4096, kLongChunk = 8192;   ///< a prompt's rows at a time: where two cards take turns, and on one card
    /// Without --prefill: every chunk brings most of the experts off the card up again, so one card reads a long prompt in fewer;
    /// a second card would wait longer for its first rows.
    static int usual_chunk(size_t cards) { return cards > 1 ? kChunk : kLongChunk; }

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = 0;
    basalt::oldgpu::DecodeWindows windows_;   ///< rows a drafted window may hold (--spec), and one of copies
    std::unique_ptr<Stage> first_;
    std::unique_ptr<basalt::oldgpu::SecondStage<Stage>> second_;
    std::vector<Stage*> stages_;         ///< first_ and the second card's
    std::unique_ptr<HeadPart> head_rest_;   ///< on the card that does not run the last layers; it reads and writes the last stage's host memory
    int64_t pos_ = 0;
    int last_rows_ = 0;
    int decoded_ = 0;                    ///< rows of the last feed, if it decoded them
    Stage::Rows how_ = Stage::Rows::prompt;   ///< the rows of the prompt being read
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back
    std::string err_;
};

}  // namespace basalt::models::nemotronh::oldgpu
