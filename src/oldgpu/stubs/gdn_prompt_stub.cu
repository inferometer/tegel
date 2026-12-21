// src/oldgpu/stubs/gdn_prompt_stub.cu - old-GPU profile replacement for src/kernels/cuda/gdn_prompt.cu.
//
// The prompt GDN recurrence uses mbarrier/TMA and cluster-scope fences (sm_90+); ptxas rejects it on Pascal through
// Ampere. gdn_prompt_supported() reports false (the model load refuses through it), gdn_work_bytes keeps its exact
// formula for layout, and any launch fails loudly.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "prompt GDN %s is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)", what);
    std::exit(1);
}

constexpr int64_t kChunkTokens = 16;
constexpr uint64_t kQkChunkBytes = 8192;    // gdn_prompt.cu's QkChunk
constexpr uint64_t kControlBytes = 2304;    // gdn_prompt.cu's Control

}  // namespace

bool gdn_prompt_supported(int, int, int, int) { return false; }
void gdn_gates(const float*, const float*, const float*, float*, float*, int64_t, void*, int) { unavailable("gdn_gates"); }
uint64_t gdn_work_bytes(int64_t T, int v_heads) {
    const int64_t chunks = (T + kChunkTokens - 1) / kChunkTokens;
    const uint64_t kh = (v_heads == 16) ? 8u : 16u;
    return (uint64_t) chunks * (kh * kQkChunkBytes + (uint64_t) v_heads * kControlBytes);
}
void gdn_recurrence(float*, float*, const float*, const float*, const float*, const float*, const float*, const float*, float,
                    void*, void*, uint16_t*, int64_t, void*, GdnGate, float*, uint8_t*, float*, int, int8_t*, float*) {
    unavailable("gdn_recurrence");
}
void gdn_recurrence_bf16(float*, float*, const uint16_t*, const float*, const float*, const float*, const uint16_t*, const float*,
                         float, void*, void*, int64_t, void*, GdnGate, uint8_t*, float*, uint16_t*, float*, int, int8_t*,
                         float*, uint16_t*) {
    unavailable("gdn_recurrence_bf16");
}
void gdn_row_amax_hook(const GdnRowAmaxHook*) {}
void gdn_prompt_warm() {}

}  // namespace basalt::kernels
