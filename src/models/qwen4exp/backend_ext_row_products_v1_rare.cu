// src/models/qwen4exp/backend_ext_row_products_v1_rare.cu - row_products' kernel for up to one token, the types few packs have.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kFewProducts> row_products_fn_v1_rare() { return row_products_kernel<1, kFewProducts, true, true>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
