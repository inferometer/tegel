// src/oldgpu/row_product_k.cu - row_product.hpp for ggml's plain and K types.
#include "oldgpu/row_product.cuh"
#include "oldgpu/row_spans_k.cuh"

namespace basalt::oldgpu {

bool row_product_k(backend::QuantFormat fmt, const RowCall& c) {
    using enum backend::QuantFormat;
    switch (fmt) {
        case Q2_K: row::launch_rows<Q2_K, 2, 2>(c); return true;
        case Q3_K: row::launch_rows<Q3_K, 2, 2>(c); return true;
        case Q4_K: row::launch_rows<Q4_K, 2, 2>(c); return true;
        case Q5_K: row::launch_rows<Q5_K, 2, 2>(c); return true;
        case Q6_K: row::launch_rows<Q6_K, 2, 2>(c); return true;
        case Q4_0: row::launch_rows<Q4_0, 2, 2>(c); return true;
        case Q4_1: row::launch_rows<Q4_1, 2, 2>(c); return true;
        case Q5_0: row::launch_rows<Q5_0, 2, 2>(c); return true;
        case Q5_1: row::launch_rows<Q5_1, 2, 2>(c); return true;
        case Q8_0: row::launch_rows<Q8_0, 2, 2>(c); return true;
        default: return false;
    }
}

}  // namespace basalt::oldgpu
