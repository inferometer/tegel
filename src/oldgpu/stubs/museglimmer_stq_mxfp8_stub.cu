// src/oldgpu/stubs/museglimmer_stq_mxfp8_stub.cu - old-GPU profile replacement for stq_prompt_mxfp8.cu.
//
// The Muse Glimmer MXFP8 prompt path uses the Blackwell block-scaled MXFP8 MMA (mxf8f6f4), which ptxas rejects on
// Pascal through Ampere. The old-GPU profile defaults the prompt mode to the FP16 path (guarded in stq_prompt.cu);
// prepare_device is a no-op and any explicit MXFP8-mode call throws rather than starting an absent kernel.
#include "../../models/museglimmer/kernels/stq_prompt_internal.cuh"

#include <stdexcept>

namespace basalt::models::museglimmer::stq_detail {

void stq_prompt_mxfp8_prepare_device() {}

void stq_prompt_mxfp8_gemm(const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqPromptScratch&,
                           cudaStream_t) {
    throw std::runtime_error("museglimmer stq_prompt_mxfp8 is unavailable in an old-GPU build (needs sm_120a MXFP8 MMA)");
}
void stq_prompt_mxfp8_swiglu(const StqDenseMat&, const StqDenseMat&, const void*, bool, float*, uint16_t*, int,
                             const StqPromptScratch&, cudaStream_t) {
    throw std::runtime_error("museglimmer stq_prompt_mxfp8 is unavailable in an old-GPU build (needs sm_120a MXFP8 MMA)");
}
void stq_prompt_mxfp8_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const void*, bool, const float*, float,
                          float*, int64_t, int, const StqPromptScratch&, cudaStream_t) {
    throw std::runtime_error("museglimmer stq_prompt_mxfp8 is unavailable in an old-GPU build (needs sm_120a MXFP8 MMA)");
}

}  // namespace basalt::models::museglimmer::stq_detail
