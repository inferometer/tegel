// src/models/qwen4exp/backend_ext_row_products_v2_ahead.cu - row_products' kernel for up to two tokens, long rows read ahead.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
template void launch_products<2, kRowProducts, true>(const RowProductsArgs&, const int*, const bool*);
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
