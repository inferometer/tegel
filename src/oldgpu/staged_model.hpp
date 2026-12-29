// src/oldgpu/staged_model.hpp - staged.hpp on the cards: the second stage behind the first (second_stage.hpp), a parked
// chat's cells at the links' speed (cell_copies.hpp), and a stage's tally from its tier of routed experts.
//
// A model's runtime is then two classes:
//   class Stage { ... };                                   // StageOfLayers: its layers [first, last) on one card
//   class Model final : public model::LoadedModel, private oldgpu::Staged<Stage> {
//       plan():   open the pack, fill Stage::Setup, lay() (lay.hpp), open_stages(), set context_, chunk_, window_
//       attach(): sessions.push_back(model::make_conversation_session(*this, "fp16"));
//       vocab(), cells(positions), and what only this model has (a drafter, n-gram rows, pictures)
//   };
#pragma once

#include "oldgpu/cell_copies.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/second_stage.hpp"
#include "oldgpu/staged.hpp"

namespace basalt::oldgpu {

/// A stage's tally() from its tier; a stage without routed experts returns {}.
inline ExpertTally tally_of(const RoutedExperts& e) {
    ExpertTally t;
    t.places = e.slots(), t.total = e.total();
    t.hits = e.hits(), t.lookups = e.lookups();
    t.vram = static_cast<uint64_t>(e.bytes()), t.ram = e.held_bytes(), t.file = e.in_file_bytes();
    for (const auto& side : e.sides()) t.cards.push_back({side->device(), side->card.places(), static_cast<uint64_t>(side->card.bytes())});
    return t;
}

template <StageOfLayers Stage>
class Staged : public StagedOn<Stage, SecondStage<Stage>> {
public:
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return cell_copies_.run(pieces, to_host); }

private:
    CellCopies cell_copies_;   // conversations on their way to RAM and back
};

}  // namespace basalt::oldgpu
