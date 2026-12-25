// src/models/qwen4exp/oldgpu/prompt_attn_stub.cu - old-GPU profile replacement for the qwen4exp prompt/decode attention
// target (qsa_prompt_attn.cu, qsa_dec_attn.cu, qsa_prompt_union.cu; src/models/qwen4exp/qwen4exp.cmake).
//
// The real kernels use Blackwell/Ada hardware E2M1/E4M3 conversions and mbarrier/TMA (cvt.rn.f16x2.e2m1x2, FP8
// block-scaled MMA); ptxas rejects them on Pascal through Ampere. The capability queries return false so callers fall
// back to their non-fused decode paths; direct calls fail loudly rather than launching an absent cubin.
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "qwen4exp QSA attention %s is unavailable in an old-GPU build (needs sm_89+ FP8/FP4 conversions)",
                       what);
    std::exit(1);
}

}  // namespace

bool qsa_prompt_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
                           int64_t, void*) {
    return false;
}
bool qsa_prompt_attn_gated(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                           const float*, uint16_t*, int64_t, void*) {
    return false;
}
uint64_t qsa_prompt_union_scratch_bytes(int64_t) { return 0; }
bool qsa_prompt_attn_union(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
                           const float*, uint16_t*, int64_t, void*, uint64_t, void*, int8_t*, float*) {
    return false;
}
bool qsa_prompt_attn_union_bf16(const uint16_t*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                                const uint16_t*, uint16_t*, int64_t, void*, uint64_t, void*, int8_t*, float*) {
    return false;
}
bool qsa_prompt_union_nvfp4_ready() { return false; }
void qsa_prompt_union_warm() {}

bool qsa_dec_attn_supported(const QsaAttnPools&, const QsaShapes&) { return false; }
void qsa_dec_attn(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*,
                  int64_t, void*, const float*, float*, void*, void*, bool) {
    unavailable("qsa_dec_attn");
}
void qsa_dec_attn_seg(const float*, const QsaSegTable&, int, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
                      float*, int64_t, void*, const float*, float*, void*, bool) {
    unavailable("qsa_dec_attn_seg");
}

}  // namespace basalt::kernels
