// src/models/qwen4exp/backend_ext_row_products_v8_ahead.cu - row_products' kernel for up to eight tokens, long rows read ahead.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kRowProducts> row_products_fn_v8_ahead() { return row_products_kernel<8, kRowProducts, true>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
