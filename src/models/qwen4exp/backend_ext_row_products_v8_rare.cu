// src/models/qwen4exp/backend_ext_row_products_v8_rare.cu - row_products' kernel for up to eight tokens, the types few packs have.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
ProductsKernel<kRowProducts> row_products_fn_v8_rare() { return row_products_kernel<8, kRowProducts, true, true>; }
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
