// src/oldgpu/row_product_fp.cu - row_product.hpp for the types whose codes are small floats.
#include "oldgpu/row_product.cuh"
#include "oldgpu/row_spans_fp.cuh"

namespace basalt::oldgpu {

bool row_product_fp(backend::QuantFormat fmt, const RowCall& c) {
    using enum backend::QuantFormat;
    switch (fmt) {
        case MXFP4: row::launch_rows<MXFP4, 2, 2>(c); return true;
        case MXFP8: row::launch_rows<MXFP8, 1, 2>(c); return true;
        default: return false;
    }
}

}  // namespace basalt::oldgpu
