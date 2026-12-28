// src/models/qwen4exp/oldgpu_unread_flags.hpp - the flags the model takes and its runtime for cards before RTX 40 does not read.
#pragma once

#include "basalt/model/flag_table.hpp"

#include <vector>

namespace basalt::models::qwen4exp {

inline std::vector<model::Flag> oldgpu_unread_flags() {
    using F = model::Flag;
    return {
        // the drafters inside a pack
        F::dmtp_weights, F::mtp_max_t, F::relaxed_drafting,
        // the n-gram table's direct reads
        F::ple_row_cache, F::ple_inflight, F::ple_delay_us,
        // memory
        F::kv_disk, F::vram_elastic, F::vram_segment_mib, F::shared_expert_arena, F::adapt_every, F::adapt_decay, F::adapt_swaps,
        F::peer_adapt_swaps, F::peer_exclusive, F::expert_profile_save, F::expert_profile_save_every,
        // the prompt
        F::prefill, F::prefill_until, F::short_read, F::no_prompt_split,
        // what changes the model's output
        F::route_prior, F::route_tail_skip, F::control_vector, F::control_vector_scaled, F::control_vector_layer_range, F::cvec_mode,
        F::cvec_dir,
        // measurements and tests
        F::dump_residual, F::dump_routing, F::dump_mixed, F::dump_final_r, F::no_capture, F::no_pool, F::stage_timing, F::graph_only,
        F::gpu_only_full, F::gpu_stages, F::stats, F::profile, F::wait_stats, F::force_zero_doorbell, F::exp,
    };
}

}  // namespace basalt::models::qwen4exp
