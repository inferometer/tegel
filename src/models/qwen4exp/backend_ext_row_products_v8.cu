// src/models/qwen4exp/backend_ext_row_products_v8.cu - row_products' kernel for up to eight tokens, short rows.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kRowProducts> row_products_fn_v8() { return row_products_kernel<8, kRowProducts, false>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
