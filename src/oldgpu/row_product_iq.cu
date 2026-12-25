// src/oldgpu/row_product_iq.cu - row_product.hpp for IQ4_NL, IQ4_XS and Q2_0.
#include "oldgpu/row_product.cuh"

namespace basalt::oldgpu {

bool row_product_iq(backend::QuantFormat fmt, const RowCall& c) {
    using enum backend::QuantFormat;
    switch (fmt) {
        case Q2_0: row::launch_rows<Q2_0, 1, 2>(c); return true;
        case IQ4_NL: row::launch_rows<IQ4_NL, 1, 2>(c); return true;
        case IQ4_XS: row::launch_rows<IQ4_XS, 1, 2>(c); return true;
        default: return false;
    }
}

}  // namespace basalt::oldgpu
