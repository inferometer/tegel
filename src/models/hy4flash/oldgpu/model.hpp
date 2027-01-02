// src/models/hy4flash/oldgpu/model.hpp - Hy4-flash and Hy4.1-flash on cards without FP8 tensor cores (sm_61, sm_75, sm_86):
// one conversation over one card, a card with a helper card for the experts, or the layers split over two cards. The
// conversation itself is oldgpu::Staged (the feeds, the second card behind the first, K/V room, kept rows of a window,
// parked cells); this class opens the pack, lays the stages, and reads the Engram table's rows for each feed.
#pragma once

#include "basalt/backend/types.hpp"
#include "basalt/core/layer_cut.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/hy4flash/oldgpu/stage.hpp"
#include "models/hy4flash/pack.hpp"
#include "oldgpu/staged_model.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::hy4flash::oldgpu {

class Model final : public model::LoadedModel, private basalt::oldgpu::Staged<Stage> {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    static constexpr int kChunk = 4096;   ///< a prompt's rows at a time without --prefill, where the cards have the room
    static constexpr int kWindow = 8;     ///< rows a decoded feed has at most
    static constexpr int kLeastPlanned = 1024;   ///< rows of the shortest chunks a prompt is planned in: below, the kernels no longer fill the card

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    int64_t pooled_cells() const override { return pack_.geo.idx_pool; }
    bool reset() override;
    void reading(int64_t tokens, bool rounded) override;
    int next_rows(int64_t left) const override;
    /// The tokens of the conversation so far: a row's Engram rows are hashed from it and the two tokens before it.
    void set_history(const int32_t* tokens, int64_t n) override { history_.assign(tokens, tokens + n); }
    /// Stage::EngramRows.
    bool engram_rows(const int32_t* tokens, int rows, int64_t pos0, float* out, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    std::string two_cards_;
    core::LayerCut cut_;          ///< a split's, with the times of a chunk of cut_rows_ rows on each card
    int cut_rows_ = 0;            ///< 0: the layers are not divided
    core::ChunkPlan plan_;        ///< the chunks of what the feeds read together; no rows: chunks of chunk_
    std::unique_ptr<ngram::PleReader> engram_;
    std::vector<const float*> lookup_norm_;   ///< by Engram layer: [cols][values] in the mapped pack
    std::vector<int32_t> history_;
    std::vector<uint32_t> ids_;
    std::vector<uint8_t> raw_;
    int engram_type_ = -1;   ///< the Engram table's rows as the pack has them, a backend::QuantFormat
};

}  // namespace basalt::models::hy4flash::oldgpu
