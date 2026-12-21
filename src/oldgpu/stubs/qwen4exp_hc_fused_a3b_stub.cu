// src/oldgpu/stubs/qwen4exp_hc_fused_a3b_stub.cu - old-GPU profile replacement for hc_fused_a3b.cu.
//
// The 2048-wide variant of the fused hyper-connection read; see qwen4exp_hc_fused_stub.cu.
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cstdlib>

namespace basalt::kernels {

bool hc_fused_supported_a3b() { return false; }
void hc_fused_set_debug_a3b(unsigned long long*) {}
void hc_fused_read_a3b(const HcFusedArgs&, void*) {
    basalt::log::error("basalt", "qwen4exp hc_fused_read_a3b is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)");
    std::exit(1);
}

}  // namespace basalt::kernels
