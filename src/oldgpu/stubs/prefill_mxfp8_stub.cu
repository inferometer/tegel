// src/oldgpu/stubs/prefill_mxfp8_stub.cu - old-GPU profile replacement for src/prefill/moe_mxfp8.cu + mx8_dense.cu.
//
// Both files require the Blackwell block-scaled MXFP8/MXFP4 MMA (and TMA/mbarrier in the dense tiles); ptxas rejects
// them on Pascal through Ampere. Only host size helpers are needed by planning; shape checks report false so callers
// steer to another product instead of launching, and the remaining launches refuse loudly.
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::mxfp8 {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prefill mxfp8 %s is unavailable in an old-GPU build (needs sm_120a block-scaled MXFP8 MMA)",
                       what);
    std::exit(1);
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

void plan_blocks(const int32_t*, int, int32_t*, void*) { unavailable("plan_blocks"); }
void plan_blocks_w4(const int32_t*, int, int32_t*, void*) { unavailable("plan_blocks_w4"); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize_tokens"); }
void quantize_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize_f16"); }
void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) { unavailable("quantize_rows"); }
void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) {
    unavailable("swiglu_clamped_quantize");
}
void quantize_range(const float*, int64_t, int64_t, void*, int64_t, const int32_t*, const int32_t*, int64_t, void*) {
    unavailable("quantize_range");
}
void write_table(const BlobTable&, unsigned long long*, void*) { unavailable("write_table"); }
void run(const Product&, void*) { unavailable("run"); }

bool dense_fits(int64_t, const DenseOut*, int) { return false; }
bool dense_paired_shape_fits(int64_t, int64_t, const void*) { return false; }
bool dense_paired_fits(int64_t, const DenseOut&) { return false; }
bool dense_relu2_fits(int64_t, const void*, int64_t, const void*) { return false; }
void dense(const DenseOut*, int, int64_t, const void*, int64_t, bool, void*) { unavailable("dense"); }
void dense_paired(const DenseOut&, int64_t, const void*, int64_t, bool, void*) { unavailable("dense_paired"); }
void dense_relu2_mxfp8(const void*, int64_t, int64_t, const void*, int64_t, float, void*, void*) {
    unavailable("dense_relu2_mxfp8");
}

}  // namespace basalt::prefill::mxfp8
