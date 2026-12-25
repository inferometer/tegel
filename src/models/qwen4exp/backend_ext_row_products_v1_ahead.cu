// src/models/qwen4exp/backend_ext_row_products_v1_ahead.cu - row_products' kernel for up to one token, long rows read ahead.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
template void launch_products<1, kFewProducts, true>(const RowProductsArgs&, const int*, const bool*);
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
