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

struct HistoryPlace;   // oldgpu_history_rule.hpp
struct HistoryRam;

struct Card {
    backend::Device* device = nullptr;
    const backend_ext::Ops* ops = nullptr;
};

/// The free RAM as every decision takes it. A reading that fails counts as enough, and then nothing is page-locked.
struct RamRoom {
    bool known = false;               ///< the free RAM could be read
    bool mapped = false;              ///< --mmap-experts: they stay in the file, and the page cache keeps what it can
    uint64_t room = UINT64_MAX;       ///< beside the reserve and `conversations`
    uint64_t experts = 0;             ///< of it, what experts may page-lock: at most --resident-budget-gib
    /// Whether the page cache has room for `off` bytes of experts that are on no card. Else those not held are read around it.
    bool caches(uint64_t off) const { return mapped || room >= off; }
    uint64_t conversations = 0;       ///< set aside before that: a server's checkpoints, and one parked conversation of a full context or what share_ram()'s bound leaves of it
};
/// `all`: the bytes of all experts; when they fit, conversations get what they leave. `history`: a K/V that will take RAM before them and has not yet.
RamRoom ram_for_experts(const Options& o, const core::ModelGeometry& gm, uint64_t all, uint64_t history = 0);
/// The RAM that choose_history() weighs, as it is now: for a K/V of `kv` bytes beside experts of `all`.
HistoryRam history_ram(const Options& o, const core::ModelGeometry& gm, uint64_t all, uint64_t kv);

/// Runs one text prompt + decode session on an old-GPU card, or with its layers split over two, or serves requests one at a time (--serve).  Returns the process exit code: 0 on success, 2 for an
/// unsupported request/configuration (with a logged reason), 1 for a load/execution failure (logged).
/// `history`: the plan's choice for a long context's K/V.
int run_oldgpu_runtime(Options& o, core::ModelFile& model_file, const core::ModelGeometry& gm, int64_t n_vocab,
                       float model_eps, const std::vector<Card>& cards, const HistoryPlace& history);

}  // namespace oldgpu
}  // namespace basalt::models::qwen4exp
