// src/models/qwen4exp/backend_ext_row_products_v1_ahead.cu - row_products' kernel for up to one token, long rows read ahead.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kFewProducts> row_products_fn_v1_ahead() { return row_products_kernel<1, kFewProducts, true>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
