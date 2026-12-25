// src/oldgpu/dense_rows_iq.cu - dense_rows.hpp for the types with codebooks, and Q2_0.
#include "oldgpu/dense_rows.cuh"

namespace basalt::oldgpu {

bool rows_launch_iq(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows) {
    using enum backend::QuantFormat;
    switch (static_cast<backend::QuantFormat>(m.type)) {
        case IQ2_XXS: return rows::launch_rows<IQ2_XXS, 1, 1>(s, m, x, out, ld_out, rows);
        case IQ2_XS: return rows::launch_rows<IQ2_XS, 1, 1>(s, m, x, out, ld_out, rows);
        case IQ2_S: return rows::launch_rows<IQ2_S, 1, 1>(s, m, x, out, ld_out, rows);
        case IQ3_XXS: return rows::launch_rows<IQ3_XXS, 1, 1>(s, m, x, out, ld_out, rows);
        case IQ3_S: return rows::launch_rows<IQ3_S, 1, 1>(s, m, x, out, ld_out, rows);
        case IQ4_NL: return rows::launch_rows<IQ4_NL, 1, 1>(s, m, x, out, ld_out, rows);
        case IQ4_XS: return rows::launch_rows<IQ4_XS, 1, 1>(s, m, x, out, ld_out, rows);
        case Q2_0: return rows::launch_rows<Q2_0, 1, 1>(s, m, x, out, ld_out, rows);
        default: return false;
    }
}

}  // namespace basalt::oldgpu
