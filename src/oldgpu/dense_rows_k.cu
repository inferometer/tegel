// src/oldgpu/dense_rows_k.cu - dense_rows.hpp for ggml's plain and K types.
#include "oldgpu/dense_rows.cuh"

namespace basalt::oldgpu {

bool rows_launch_k(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows) {
    using enum backend::QuantFormat;
    switch (static_cast<backend::QuantFormat>(m.type)) {
        case Q2_K: return rows::launch_rows<Q2_K, 1, 1>(s, m, x, out, ld_out, rows);
        case Q3_K: return rows::launch_rows<Q3_K, 1, 1>(s, m, x, out, ld_out, rows);
        case Q4_K: return rows::launch_rows<Q4_K, 1, 1>(s, m, x, out, ld_out, rows);
        case Q5_K: return rows::launch_rows<Q5_K, 1, 1>(s, m, x, out, ld_out, rows);
        case Q6_K: return rows::launch_rows<Q6_K, 1, 1>(s, m, x, out, ld_out, rows);
        case Q4_0: return rows::launch_rows<Q4_0, 1, 1>(s, m, x, out, ld_out, rows);
        case Q4_1: return rows::launch_rows<Q4_1, 1, 1>(s, m, x, out, ld_out, rows);
        case Q5_0: return rows::launch_rows<Q5_0, 1, 1>(s, m, x, out, ld_out, rows);
        case Q5_1: return rows::launch_rows<Q5_1, 1, 1>(s, m, x, out, ld_out, rows);
        default: return false;
    }
}

}  // namespace basalt::oldgpu
