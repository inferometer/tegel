// src/models/qwen4exp/backend_ext_row_products_v1.cu - row_products' kernel for up to one token, short rows.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kFewProducts> row_products_fn_v1() { return row_products_kernel<1, kFewProducts, false>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
