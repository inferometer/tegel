// src/models/qwen4exp/backend_ext_row_products_v4_ahead.cu - row_products' kernel for up to four tokens, long rows read ahead.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
template void launch_products<4, kRowProducts, true>(const RowProductsArgs&, const int*, const bool*);
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
