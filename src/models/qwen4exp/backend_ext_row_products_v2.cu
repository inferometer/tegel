// src/models/qwen4exp/backend_ext_row_products_v2.cu - row_products' kernel for up to two tokens, short rows.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kRowProducts> row_products_fn_v2() { return row_products_kernel<2, kRowProducts, false>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
