// tests/models/qwen4exp/ple_gate_reference.hpp - see ple_gate_reference.cu.
#pragma once

namespace basalt::models::qwen4exp::backend_ext {

struct PleGateReference {
    float* gated;        ///< [rows][hc * n_embd] key projection in, gated values out
    const float* value;  ///< [rows][n_embd] value projection
    const float *norm_key, *norm_query, *norm_conv, *R;
    float* normalized;   ///< [rows][hc * n_embd] the convolution's input
    int hc, n_embd;
};
void ple_gate_reference(const PleGateReference& args, int rows, void* stream);

}  // namespace basalt::models::qwen4exp::backend_ext
