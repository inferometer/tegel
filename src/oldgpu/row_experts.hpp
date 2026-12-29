// src/oldgpu/row_experts.hpp - routed experts whose matrices are rows of any type, a type for each side of a layer: in FP32
// with the CPU experts' bits, and for a long prompt chunk on the integer products, each product's input rounded to 8 bits,
// or for MXFP8 on the FP16 tensor cores, rounded to FP16.
#pragma once

#include "backend/common/mx_gemm.hpp"
#include "oldgpu/down_by_column.hpp"
#include "oldgpu/expert_product.hpp"
#include "oldgpu/row_types.hpp"
#include "oldgpu/side_queues.hpp"

namespace basalt::oldgpu {

/// Between the products. A gated expert: silu(gate) * up, or with both caps c tanh(gate / c) sigmoid(gate) * c' tanh(up / c').
/// An ungated one: max(up, 0)^2, or with up_softcap max(c' tanh(up / c'), 0)^2. A cap of 0 is none.
/// A gated expert of the newer models, each form alone: with hard limits silu(min(gate, gate_max)) * clamp(up, -up_limit,
/// up_limit) (Hy4, DeepSeek V4.1, GLM 5.3; both limits or none), or gelu_tanh(gate) * up (Gemma 4). Card, CPU and a long
/// chunk's products take them from backend/common/expert_math.hpp; experts with a tail of scales (NVFP4) have neither.
struct ExpertActivation {
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    float gate_max = 0.0f, up_limit = 0.0f;
    bool gelu = false;
    /// Neither of the newer forms.
    bool first_forms() const { return !gelu && gate_max == 0.0f && up_limit == 0.0f; }
};

class RowExperts final : public ExpertModel {
public:
    /// `who` begins the messages. `half_cores`: every card of the run has FP16 tensor cores (core::devices_tensor_cores), which MXFP8's
    /// rounded products need.
    RowExperts(ExpertShape shape, ExpertActivation act, const char* who, bool half_cores);
    bool rounds() const override;
    uint64_t bytes(int most, int total, bool rounded) const override;
    std::unique_ptr<ExpertProduct> make(int most, int total, bool rounded, uint8_t* at, std::string& err) const override;
    bool on_cpu(const Host& h, std::string& err) const override;
    const core::ExpertForm* ram_form(int layer) const override { return forms_[static_cast<size_t>(layer)].get(); }
    bool ram_form_on_card() const override { return by_column_; }

private:
    std::vector<std::shared_ptr<DownByColumn>> forms_;   ///< by layer: after a squared ReLU, an MXFP4 or Q4_0 down matrix by columns
    bool by_column_ = false;                     ///< the cards have a product by columns for every layer's
    ExpertActivation act_;
    const char* who_;
    bool half_cores_;
};

constexpr int kItemsInLaunch = 64;   ///< items that travel in a launch's arguments
/// Bytes behind an expert's down rows: NVFP4 experts have their scales {gate, up, down, 0} there, in FP32.
size_t scale_tail(int up_type, int down_type);
/// One layer's experts in FP32: h[i] = the activation of items[i].blob's gate and up rows times x[items[i].row], then
/// out[items[i].dst] = its down rows times h[i]. Runs of 4, 2 and 1. h holds items * n_ff floats. Up to kItemsInLaunch items
/// travel with the launches; more are copied to `on_card`, from page-locked memory that stays as it is until then.
/// With `side`, whose first two queues must be free, runs of different lengths that need a launch each go side by side; s waits for them.
bool row_experts(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const backend::mx::Item* items,
                 backend::mx::Item* on_card, const backend::mx::Runs& runs, const float* x, float* h, float* out, std::string& err, const SideQueues* side = nullptr);
/// Whether one of the layer's types is read through a table in shared memory (IQ1, IQ2, IQ3): runs of 1 and longer ones share a launch.
bool runs_share_launch(const ExpertLayer& l);
/// Its first half alone: h[i], for a second product of another kind (q4_by_column.hpp).
bool row_hidden(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const backend::mx::Item* items, backend::mx::Item* on_card,
                const backend::mx::Runs& runs, const float* x, float* h, std::string& err);
/// h[rows][n_ff] = the gated activation of gu[rows][2 n_ff], a row's gate values before its up values: a long chunk's, for the
/// forms that !first_forms().
bool gated_values(cudaStream_t s, const float* gu, float* h, int64_t rows, int64_t n_ff, ExpertActivation act, std::string& err);
/// x = max(cap tanh(x / cap), 0)^2, or max(x, 0)^2 with cap 0, n values.
bool relu2_values(cudaStream_t s, float* x, int64_t n, float cap, std::string& err);

}  // namespace basalt::oldgpu
