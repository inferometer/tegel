// src/oldgpu/row_product_k.cu - row_product.hpp for ggml's plain and K types.
#include "oldgpu/row_product.cuh"
#include "oldgpu/row_spans_k.cuh"

namespace basalt::oldgpu {

/// Before sm_70 a second weight row costs more threads than it saves in reads of the activations.
static constexpr int kOne = row::kOldestArch < 700 ? 1 : 2;

bool row_product_k(backend::QuantFormat fmt, const RowCall& c) {
    using enum backend::QuantFormat;
    switch (fmt) {
        case Q2_K: row::launch_rows<Q2_K, kOne, 2>(c); return true;
        case Q3_K: row::launch_rows<Q3_K, kOne, 2>(c); return true;
        case Q4_K: row::launch_rows<Q4_K, kOne, 2>(c); return true;
        case Q5_K: row::launch_rows<Q5_K, kOne, 2>(c); return true;
        case Q6_K: row::launch_rows<Q6_K, kOne, 2>(c); return true;
        case Q4_0: row::launch_rows<Q4_0, kOne, 2>(c); return true;
        case Q4_1: row::launch_rows<Q4_1, kOne, 2>(c); return true;
        case Q5_0: row::launch_rows<Q5_0, kOne, 2>(c); return true;
        case Q5_1: row::launch_rows<Q5_1, kOne, 2>(c); return true;
        case Q8_0: row::launch_rows<Q8_0, kOne, 2>(c); return true;
        default: return false;
    }
}

}  // namespace basalt::oldgpu
