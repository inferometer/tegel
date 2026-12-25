// src/oldgpu/stubs/moe_tile_stub.cu - old-GPU profile replacement for src/kernels/cuda/moe_tile.cu.
//
// The tensor-core expert products convert NVFP4 / MXFP8 codes in hardware and stage weights through TMA (sm_90+); below
// that their kernels are empty. tile_layout_ok() accepts no layout, so a caller takes the grouped expert kernels; a
// direct launch refuses with a clear message.
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "moe %s is unavailable in an old-GPU build (needs sm_90 TMA and FP8/FP4 conversions)", what);
    std::exit(1);
}

}  // namespace

void gate_up_tile(const Experts&, const TilePlan&, const float*, int, uint16_t*, uint16_t*, void*) { unavailable("gate_up_tile"); }
void down_tile(const Experts&, const TilePlan&, const uint16_t*, float*, void*) { unavailable("down_tile"); }
bool tile_layout_ok(const NativeExpertLayout&) { return false; }
size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }
void rows_xh(const NativeExpertLayout&, const float*, int, uint16_t*, const void*, void*, int, void*) { unavailable("rows_xh"); }
void gate_up_layout(const NativeExpertLayout&, int, const TilePlan&, const uint16_t*, uint16_t*, void*) { unavailable("gate_up_layout"); }
void down_layout(const NativeExpertLayout&, int, const TilePlan&, const uint16_t*, float*, void*) { unavailable("down_layout"); }
void warm_layout(const NativeExpertLayout&, int, const TilePlan&, uint16_t*, uint16_t*, float*, void*) { unavailable("warm_layout"); }

}  // namespace basalt::kernels::moe
