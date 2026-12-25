// src/models/qwen4exp/oldgpu/hc_fused_stub.cu - old-GPU profile replacement for hc_fused.cu.
//
// The fused hyper-connection read opens with TMA tensor maps and mbarriers (sm_90+), which ptxas rejects on Pascal
// through Ampere. The capability queries report false so callers take the BF16 fused_gr / non-hc8 paths; the 8-bit
// copy registry is disabled (hc8_enabled false keeps the BF16 matrices) and any direct read fails loudly.
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "qwen4exp %s is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)", what);
    std::exit(1);
}

}  // namespace

bool hc8_enabled() { return false; }
bool hc8_only() { return false; }
void hc8_prepare(const uint16_t*, int, int) {}
const void* hc8_register(const uint16_t*, int, int, int8_t** q, uint16_t** s) {
    if (q != nullptr) *q = nullptr;
    if (s != nullptr) *s = nullptr;
    return nullptr;
}
bool hc8_lookup(const void*, const int8_t**, const uint16_t**, size_t*) { return false; }
size_t hc8_bytes() { return 0; }
const void* hc8_adopt(const uint16_t*, int, int) { return nullptr; }
bool hc8_view(const void*, Hc8View&) { return false; }
void hc8_dequant_bf16(const Hc8View&, int64_t, int64_t, uint16_t*, void*) { unavailable("hc8_dequant_bf16"); }

bool hc_fused_q8_rows_ok() { return false; }
unsigned hc_fused_pub_arrivals() { return 0; }
bool hc_fused_supported() { return false; }
void hc_fused_init() {}
void hc_fused_read(const HcFusedArgs&, void*) { unavailable("hc_fused_read"); }
void hc_fused_set_debug(unsigned long long*) {}
void hc_test_hold_sms(int, int*, int*, void*) { unavailable("hc_test_hold_sms"); }

}  // namespace basalt::kernels
