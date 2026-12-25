// include/basalt/models/qwen4exp/oldgpu_runtime.hpp - Qwen4 old-GPU text runtime entry point.
//
// The model-owned old-GPU forward loop lives behind this entry point: it loads the pack's dense/native weights through
// the backend codec, keeps routed expert blobs host-backed through OpTable::cpu (CpuExpertOps), gathers the PLE
// n-gram table from the mapped pack on the host, and drives the Qwen4 extension ops (linear/rms_norm/add_rows/norm_rope/
// hc/gdn/qsa/ple/shared_expert_gated) plus host router/sampling for one single-slot text session.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core {
class ModelFile;
struct ModelGeometry;
}  // namespace basalt::core

namespace basalt::backend {
class Device;
}  // namespace basalt::backend

namespace basalt::models::qwen4exp {

struct Options;

namespace backend_ext {
struct Ops;
}  // namespace backend_ext

namespace oldgpu {

struct Card {
    backend::Device* device = nullptr;
    const backend_ext::Ops* ops = nullptr;
};

/// Runs one text prompt + decode session on an old-GPU card, or with its layers split over two, or serves requests one at a time (--serve).  Returns the process exit code: 0 on success, 2 for an
/// unsupported request/configuration (with a logged reason), 1 for a load/execution failure (logged).
int run_oldgpu_runtime(Options& o, core::ModelFile& model_file, const core::ModelGeometry& gm, int64_t n_vocab,
                       float model_eps, const std::vector<Card>& cards);

}  // namespace oldgpu
}  // namespace basalt::models::qwen4exp
