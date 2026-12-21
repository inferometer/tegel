// src/oldgpu/stubs/prefill_fp8_stub.cu - old-GPU profile replacement for src/prefill/fp8_gemm.cu.
//
// The real product is the Blackwell/Ada block-scaled FP8 MMA with TMA and mbarrier; ptxas rejects it on every
// Pascal-through-Ampere target. Layout helpers keep their exact arithmetic so host planning still works; every
// launch refuses loudly instead of starting a kernel that has no cubin on these cards.
#include "basalt/log.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::fp8 {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prefill fp8 %s is unavailable in an old-GPU build (needs sm_89+ block-scaled FP8 MMA/TMA)", what);
    std::exit(1);
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float) + 16; }
float* act_scales(void* act, int64_t rows, int64_t cols) { return (float*) ((uint8_t*) act + scale_off(rows, cols)); }

void quantize(const float*, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize"); }
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, void*) { unavailable("rms_norm_quantize"); }
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, uint16_t*, void*) {
    unavailable("rms_norm_quantize");
}
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { unavailable("gemm_segmented"); }
void gemm(const uint8_t*, int64_t, int64_t, const float*, const void*, int64_t, void*, int64_t, Epilogue, void*) {
    unavailable("gemm");
}

}  // namespace basalt::prefill::fp8
