// src/oldgpu/stubs/prefill_q8_stub.cu - old-GPU profile replacement for src/prefill/q8_gemm.cu.
//
// The real product uses TMA and mbarrier (sm_90+), which ptxas rejects on Pascal through Ampere. The pure layout
// helpers keep their exact formulas; launches refuse with a clear message instead of a missing cubin.
#include "basalt/log.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::q8 {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prefill q8 %s is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)", what);
    std::exit(1);
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t*, int64_t, int64_t, uint16_t*, void*) { unavailable("transpose_scales"); }
void quantize(const float*, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize"); }
void quantize_h(const uint16_t*, bool, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize_h"); }
void from_q8_0(const void*, int64_t, int64_t, int64_t, int8_t*, uint16_t*, void*) { unavailable("from_q8_0"); }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { unavailable("gemm_segmented"); }
void gemm(const int8_t*, const uint16_t*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue, void*) {
    unavailable("gemm");
}

}  // namespace basalt::prefill::q8
