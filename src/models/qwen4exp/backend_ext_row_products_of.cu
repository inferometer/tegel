// src/models/qwen4exp/backend_ext_row_products_of.cu - row_products' kernels for one token's products of one format, before sm_70.
#include "models/qwen4exp/backend_ext_row_products.cuh"
#include "oldgpu/row_lanes_q8.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

/// All but the Q8_0 rows by lanes have format Only: that format's decoder, dot_lanes_q8 and no other.
template <QuantFormat Only, bool Round, bool Ahead>
__global__ void row_format_kernel(ProductsKernelArgs<kFewProducts> a) {
    if constexpr (row::kBeforeSm70) {
        int k = 0, before = 0;
        while (static_cast<int>(blockIdx.x) >= a.end[k]) before = a.end[k++];
        const RowProduct& p = a.p[k];
        const int block = static_cast<int>(blockIdx.x) - before;
        if (!(p.fmt == QuantFormat::Q8_0 && a.lanes[k])) {
            if constexpr (Only != kAnyFormat) run_product<1, Ahead, false, Only, Round>(p, block, a.lanes[k]);
            return;
        }
        const int r = block * kLaneRows + (threadIdx.x >> 5);
        if (r >= p.rows) return;
        const uint8_t* w = static_cast<const uint8_t*>(p.data) + r * p.row_bytes;
        const float* x = p.x + p.token[0] * static_cast<int64_t>(p.x_stride);
        const float s = p.as_bf16 ? row::dot_lanes_q8<true>(w, x, p.cols) : row::dot_lanes_q8<false>(w, x, p.cols);
        if ((threadIdx.x & 31) == 0) p.out[r] = p.post == RowPost::ScaledSilu ? math::silu(s * p.scale) : s;
    }
}

}  // namespace

ProductsKernel<kFewProducts> row_products_fn_of(QuantFormat fmt, bool as_bf16, bool long_rows) {
    switch (fmt) {
        case kAnyFormat: return row_format_kernel<kAnyFormat, false, false>;
        case QuantFormat::BF16: return row_format_kernel<QuantFormat::BF16, false, true>;
        case QuantFormat::Q6_K:
            if (long_rows) return as_bf16 ? nullptr : row_format_kernel<QuantFormat::Q6_K, false, true>;
            return as_bf16 ? row_format_kernel<QuantFormat::Q6_K, true, false> : row_format_kernel<QuantFormat::Q6_K, false, false>;
        default: return nullptr;
    }
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
