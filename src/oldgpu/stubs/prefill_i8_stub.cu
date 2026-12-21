// src/oldgpu/stubs/prefill_i8_stub.cu - old-GPU profile replacement for src/prefill/i8_gemm.cu.
//
// The real W8A8 int8-plane product uses TMA, mbarrier and transformer-engine scratch layouts (sm_90+); ptxas rejects
// it on Pascal through Ampere. Plane size helpers keep their formulas; the launch entry points refuse loudly.
#include "basalt/log.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::i8 {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prefill i8 %s is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)", what);
    std::exit(1);
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + scale_off(rows, cols));
}

void quantize(const void*, In, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize"); }
void quantize_into(const void*, In, int64_t, int64_t, int64_t, int8_t*, float*, void*) { unavailable("quantize_into"); }
Route route(const Segment*, int, int64_t, int64_t, Epilogue, size_t) { return {}; }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*, void*, size_t, const float*) {
    unavailable("gemm_segmented");
}
void gemv_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*, const float*) {
    unavailable("gemv_segmented");
}
void gemm(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue, void*) { unavailable("gemm"); }

}  // namespace basalt::prefill::i8
