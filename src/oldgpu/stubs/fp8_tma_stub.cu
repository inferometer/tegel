// src/oldgpu/stubs/fp8_tma_stub.cu - old-GPU profile replacement for src/kernels/cuda/fp8_gemm.cu.
//
// The NInfer inline FP8 GEMM templates (include/basalt/kernels/fp8_tma/*.cuh) use TMA and mbarrier (sm_90+), which
// ptxas rejects on Pascal through Ampere. Every entry point refuses loudly instead of launching a missing cubin.
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "fp8_a8 %s is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)", what);
    std::exit(1);
}

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t*, int, int, std::uint8_t*, float*, void*) { unavailable("quantize_bf16"); }
void fp8_a8_quantize_f32(const float*, int, int, std::uint8_t*, float*, void*) { unavailable("quantize_f32"); }
void fp8_a8_gemm_bf16(const Fp8A8Gemm&, std::uint16_t*, void*) { unavailable("gemm_bf16"); }
void fp8_a8_gemm_f32(const Fp8A8Gemm&, float*, void*) { unavailable("gemm_f32"); }
void fp8_a8_swiglu_bf16(const Fp8A8Gemm&, std::uint16_t*, void*) { unavailable("swiglu_bf16"); }
void fp8_a8_shared_down_f32(const Fp8A8Gemm&, const float*, const float*, float*, void*) { unavailable("shared_down_f32"); }

}  // namespace basalt::kernels
