// src/models/qwen4exp/backend_ext_row_products_v4.cu - row_products' kernel for up to four tokens, short rows.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kRowProducts> row_products_fn_v4() { return row_products_kernel<4, kRowProducts, false>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
