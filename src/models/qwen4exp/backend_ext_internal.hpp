// src/models/qwen4exp/backend_ext_internal.hpp - private declarations shared by backend_ext.cpp and the portable
// CUDA extension kernels.  Not installed / not public.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// The model-owned portable CUDA op table (Phase 1 + QSA Phase 2: all 14 ops).  Defined in
/// backend_ext_kernels.cu (Phase 1 ops) and backend_ext_qsa.cu (QSA entries via the functions below), compiled
/// only for old-GPU profiles (TEGEL_KEEP_PROFILE_ARCHS TRUE).
const Ops& phase1_ops();

// QSA op entry points implemented in backend_ext_qsa.cu.
backend::Result qsa_index_append_op(backend::Device& device, const QsaIndexPlan& plan, const QsaIndexArgs& args);
backend::Result qsa_select_op(backend::Device& device, const QsaSelectPlan& plan, const QsaSelectArgs& args);
backend::Result qsa_decode_attn_op(backend::Device& device, const QsaAttnPlan& plan, const QsaAttnArgs& args);
backend::Result qsa_prompt_attn_op(backend::Device& device, const QsaAttnPlan& plan, const QsaAttnArgs& args);
backend::Result norm_rope_op(backend::Device& device, const NormRopeArgs& args);

// Implemented in backend_ext_hc_read.cu.
backend::Result row_hc_read_op(backend::Device& device, const RowHcReadArgs& args);
bool row_hc_read_in_one(backend::Device& device, const RowHcReadArgs& args);   ///< the op takes one launch for it

/// Whether the format is one of QWEN4_RARE_DENSE_FORMATS.
constexpr bool rare_dense_format(backend::QuantFormat f) {
    switch (f) {
#define RARE(F) case backend::QuantFormat::F:
        QWEN4_RARE_DENSE_FORMATS(RARE)
#undef RARE
        return true;
        default: return false;
    }
}
/// Launches those of the checked products whose weights have such a format.  Implemented in backend_ext_row_rare.cu.
void launch_rare_products(const RowProductsArgs& args);

// One-row op entry points implemented in backend_ext_row.cu.
backend::Result row_products_op(backend::Device& device, const RowProductsArgs& args);
backend::Result check_hc_open(const RowHcOpenArgs& args, const RowHcOpenArgs& first);   ///< first: the tokens share its shape
backend::Result row_hc_open_op(backend::Device& device, const RowHcOpenArgs* tokens, int count);
backend::Result row_gdn_op(backend::Device& device, const GdnPlan& plan, const RowGdnArgs& args);
backend::Result row_gdn_keep_op(backend::Device& device, const RowGdnKeepArgs& args);
backend::Result row_history_keep_op(backend::Device& device, const RowHistoryKeepArgs& args);
backend::Result row_best_op(backend::Device& device, const RowBestArgs& args);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
