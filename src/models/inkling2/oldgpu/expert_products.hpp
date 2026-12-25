// src/models/inkling2/oldgpu/expert_products.hpp - Inkling 2's routed experts as the expert tier runs them: gate and up
// rows in one type, soft-capped SwiGLU, down rows in another. A long prompt chunk's run on integer tile products.
#pragma once

#include "models/inkling2/pack.hpp"
#include "oldgpu/expert_product.hpp"

namespace basalt::models::inkling2::oldgpu {

class GatedExperts final : public basalt::oldgpu::ExpertModel {
public:
    explicit GatedExperts(const Pack& p);
    bool rounds() const override;
    uint64_t bytes(int most, int total, bool rounded) const override;
    std::unique_ptr<basalt::oldgpu::ExpertProduct> make(int most, int total, bool rounded, std::string& err) const override;
    bool on_cpu(const Host& h, std::string& err) const override;

private:
    float gate_cap_ = 0.0f, up_cap_ = 0.0f;
};

}  // namespace basalt::models::inkling2::oldgpu
