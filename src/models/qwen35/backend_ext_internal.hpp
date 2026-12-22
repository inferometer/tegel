// src/models/qwen35/backend_ext_internal.hpp - private declarations shared by the qwen35 extension host registration
// and its CUDA kernel translation unit.  Not installed / not public.
#pragma once

#include "basalt/models/qwen35/backend_ext.hpp"

#include "basalt/backend/device.hpp"
#include "basalt/backend/stages/mixer.hpp"

namespace basalt::models::qwen35::backend_ext::detail {

backend::Result cuda_gdn_step(backend::Device& device, const backend::MixerPlan& plan,
                              const backend::MixerArgs& args, const dense::backend_ext::GdnArgs& gdn);
backend::Result cuda_gdn_chunk(backend::Device& device, const backend::MixerPlan& plan,
                               const backend::MixerArgs& args, const dense::backend_ext::GdnArgs& gdn);
backend::Result cuda_embed_rows(backend::Device& device, const int32_t* tokens_dev, const void* bf16_table, int rows,
                                int cols, float* out, backend::Stream stream);
backend::Result cuda_rms_norm(backend::Device& device, const float* x, const float* w, float* out, int rows, int cols,
                              float eps, backend::Stream stream);
backend::Result cuda_add_rows(backend::Device& device, const float* src, float* acc, int64_t count,
                              backend::Stream stream);
backend::Result cuda_load_mapped(backend::Device& device, float* dst, const float* src_mapped, int64_t count,
                                 backend::Stream stream);
backend::Result cuda_store_mapped(backend::Device& device, float* dst_mapped, const float* src, int64_t count,
                                  backend::Stream stream);
backend::Result cuda_wait_flag(backend::Device& device, const uint32_t* flag, uint32_t value,
                               backend::Stream stream);
backend::Result cuda_signal_flag(backend::Device& device, uint32_t* flag, uint32_t value,
                                 backend::Stream stream);

}  // namespace basalt::models::qwen35::backend_ext::detail
