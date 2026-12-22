// src/models/nemotronh/model.hpp - the nemotronh pack loader/model skeleton. It validates the pack, describes it and
// refuses cleanly with the remaining backend gaps listed rather than running wrong math before those stages exist.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemotronh/pack.hpp"

namespace basalt::models::nemotronh {

class NemotronModel final : public model::LoadedModel {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const Pack& pack() const { return pack_; }

private:
    Pack pack_;
    model::ModelDesc desc_;
};

/// The actionable refusal text for a validated pack: what is missing before a nemotronh session can run.
std::string backend_gaps_message(const Geometry& g);

}  // namespace basalt::models::nemotronh
