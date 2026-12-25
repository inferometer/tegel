// src/models/mistral5/oldgpu/expert_products.hpp - the routed experts of Mistral 5, MXFP4 rows with the capped squared
// ReLU between them, as the expert tier runs them. The int8 tensor cores take a long prompt chunk's: the weights as they
// are, each product's input rounded to 8 bits.
#pragma once

#include "models/mistral5/pack.hpp"
#include "oldgpu/expert_product.hpp"

namespace basalt::models::mistral5::oldgpu {

class Mxfp4Experts final : public basalt::oldgpu::ExpertModel {
public:
    /// `n` of the pack's MoE layers.
    Mxfp4Experts(const Geometry& g, const ExpertLayer* layers, int n);
    bool rounds() const override;
    uint64_t bytes(int most, int total, bool rounded) const override;
    std::unique_ptr<basalt::oldgpu::ExpertProduct> make(int most, int total, bool rounded, std::string& err) const override;
    bool on_cpu(const Host& h, std::string& err) const override;

private:
    float cap_ = 0.0f;
};

}  // namespace basalt::models::mistral5::oldgpu
