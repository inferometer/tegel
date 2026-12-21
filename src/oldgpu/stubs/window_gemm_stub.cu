// src/oldgpu/stubs/window_gemm_stub.cu - old-GPU profile replacement for window_gemm.cu/f8/nvfp4.
//
// The decode-window NVFP4 kernels stage weights with TMA and mbarriers (sm_90+), which ptxas rejects on Pascal through
// Ampere. Pure size/chunk helpers keep the layout constants; the workspace query reports 0 and every launch refuses
// loudly until T5/T6/T7 route decode products through the backend stage ops.
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::wgemm {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "window gemm %s is unavailable in an old-GPU build (needs sm_90 TMA/mbarrier)", what);
    std::exit(1);
}

}  // namespace

std::size_t act_bytes(int64_t K) { return (size_t) kRows * K * sizeof(uint16_t); }
int k_chunk(Format f) { return f == Format::Nvfp4 ? 256 : 128; }
void plan_device(int) {}
void workspace_need(const Call&, std::size_t& partial_floats, std::size_t& tickets) {
    partial_floats = 0;
    tickets = 0;
}
void q8_planes(const void*, int64_t, int64_t, void*, void*) { unavailable("q8_planes"); }
void pack(const float*, int64_t, int64_t, int, void*, void*) { unavailable("pack"); }
void norm_pack(const float*, const float*, float, int64_t, int, void*, float*, void*) { unavailable("norm_pack"); }
void norm_pack(const uint16_t*, const float*, float, int64_t, int, void*, float*, void*) { unavailable("norm_pack"); }
void gemm(const Call&, const void*, int, const Workspace&, void*) { unavailable("gemm"); }

}  // namespace basalt::kernels::wgemm
