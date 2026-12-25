// src/models/qwen4exp/oldgpu/peer_tiles_stub.cu - old-GPU profile replacement for dec_moe_peer_t_m{0,1}.cu.
//
// The peer window kernel on tensor-core experts needs Blackwell/Ada E2M1/E4M3 hardware conversions; ptxas rejects
// it on Pascal through Ampere. The kernel pointers are null and dec_moe_peer_tile_ok() in dec_moe_host.cuh turns
// that into a false capability check; the untile peer kernels (dec_moe_peer_q{0,1}_m{0,1}.cu) remain compiled.
#include "models/qwen4exp/kernels/dec_moe_peer.hpp"

namespace basalt::kernels {

const void* dm_peer_fn_t_m0() { return nullptr; }
const void* dm_peer_fn_t_m1() { return nullptr; }
int dm_peer_tile_smem() { return 0; }

}  // namespace basalt::kernels
