// src/oldgpu/stubs/prefill_fp4_stub.cu - old-GPU profile replacement for src/prefill/moe_fp4.cu + fp4_dense.cu.
//
// Both files run the Blackwell/Ada NVFP4 block-scaled MMA (mxf8f6f4 block_scale) and, in the expert path, TMA and
// mbarrier; ptxas rejects them on Pascal through Ampere. Pure size helpers keep the exact formulas that host layout
// uses; every launch refuses loudly (no absent kernel links silently).
#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::fp4_dense {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prefill fp4_dense %s is unavailable in an old-GPU build (needs sm_120a NVFP4 block-scaled MMA)",
                       what);
    std::exit(1);
}

constexpr int64_t kBT = 256;
int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded(rows) * (size_t) (cols / 16);
}

void quantize(const float*, int64_t, int64_t, int64_t, void*, float*, void*) { unavailable("quantize"); }
void quantize_static(const float*, int64_t, int64_t, int64_t, const float*, void*, float*, void*) {
    unavailable("quantize_static");
}
void rms_norm_quantize_static(const float*, const float*, float, int64_t, int64_t, const float*, void*, float*, void*) {
    unavailable("rms_norm_quantize_static");
}
void quantize_amax(const uint16_t*, const float*, int64_t, int64_t, int64_t, void*, float*, void*) {
    unavailable("quantize_amax");
}
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, float*, void*) {
    unavailable("rms_norm_quantize");
}
void product(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*, int64_t, bool, void*) {
    unavailable("product");
}
void product_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*) {
    unavailable("product_bf16");
}
void product_add_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*) {
    unavailable("product_add_bf16");
}
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, float*, uint16_t*, void*) {
    unavailable("rms_norm_quantize");
}
void swiglu(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t,
            uint16_t*, int64_t, void*, float*) {
    unavailable("swiglu");
}
void swiglu_f32(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*,
                int64_t, void*) {
    unavailable("swiglu_f32");
}
void swiglu_quantize_static(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*,
                            int64_t, const float*, void*, float*, void*) {
    unavailable("swiglu_quantize_static");
}

}  // namespace basalt::prefill::fp4_dense

namespace basalt::prefill::fp4 {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prefill fp4 %s is unavailable in an old-GPU build (needs sm_120a NVFP4 block-scaled MMA/TMA)",
                       what);
    std::exit(1);
}

constexpr int kKTile = 128;
constexpr int kAStage = kTileTokens * kKTile / 2 + kTileTokens * kKTile / 16;

}  // namespace

bool tma_fits(int, int) { return false; }

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

void plan(const int32_t*, int, int32_t*, void*) { unavailable("plan"); }
void rebase(const int32_t*, int, int32_t*, void*) { unavailable("rebase"); }
void plan_blocks(const int32_t*, int, int32_t*, int32_t*, void*, int32_t*) { unavailable("plan_blocks"); }
void quantize(const float*, const int32_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t, int64_t, void*,
              bool) {
    unavailable("quantize");
}
void quantize_f16(const uint16_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t, int64_t, void*) {
    unavailable("quantize_f16");
}
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, float*, void*, bool) { unavailable("quantize_tokens"); }
void quantize_tokens_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, float*, void*) { unavailable("quantize_tokens_f16"); }
void gather_tails(const Product&, size_t, float*, void*) { unavailable("gather_tails"); }
void run(const Product&, void*) { unavailable("run"); }
void run_experts(const Group&, int, int, void*) { unavailable("run_experts"); }
int run_group(const Group&, int64_t, void*) { unavailable("run_group"); }
void run_batch(const Batch&, void*) { unavailable("run_batch"); }
void run_batches_tp(const Batch*, int, const TpAmax&, void*) { unavailable("run_batches_tp"); }
void warm() {}

int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}

}  // namespace basalt::prefill::fp4
