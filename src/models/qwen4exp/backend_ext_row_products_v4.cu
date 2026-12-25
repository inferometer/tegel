// src/models/qwen4exp/backend_ext_row_products_v4.cu - row_products' kernel for up to four tokens, short rows.
#include "models/qwen4exp/backend_ext_row_products.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
template void launch_products<4, kRowProducts, false>(const RowProductsArgs&, const int*, const bool*);
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
