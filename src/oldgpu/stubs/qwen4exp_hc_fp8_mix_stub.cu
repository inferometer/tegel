// src/oldgpu/stubs/qwen4exp_hc_fp8_mix_stub.cu - old-GPU profile replacement for hc_fp8_mix.cu.
//
// The 2048-wide hyper-connection FP8 mix chain needs the block-scaled FP8 MMA (mxf8f6f4) and TMA, both sm_90/sm_120a
// only; ptxas rejects it on Pascal through Ampere. hc_fp8_mix_has() returns false so callers use the BF16/int8
// hyper-connection paths; hc_fp8_mix_read() returns false instead of launching.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "../../models/qwen4exp/kernels/hc_fp8_mix_internal.hpp"

#include <cstdint>

namespace basalt::kernels {

void hc_fp8_mix_register(const void*, const std::uint8_t*, const std::uint16_t*) {}
bool hc_fp8_mix_has(const void*) { return false; }
bool hc_fp8_mix_read(const HcFusedArgs&, void*) { return false; }

namespace hc_fp8_mix_internal {
bool read_on(const HcFusedArgs&, Route, void*) { return false; }
bool stream_kernel(const HcFusedArgs&, bool, void*) { return false; }
}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
