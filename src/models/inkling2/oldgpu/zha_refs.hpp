// src/models/inkling2/oldgpu/zha_refs.hpp - the reference queries of --kv zha: for every pass of a full layer and every
// key/value head the queries that weigh a chunk's keys into its summaries.
#pragma once

#include "models/inkling2/pack.hpp"

#include <string>
#include <vector>

namespace basalt::models::inkling2::oldgpu {

/// The full layers' visits by layer and pass, the order of a stage's state; `refs` [visits][kv heads][kRefs][kDim] in that
/// order, from the file that ships with the engine (data/zha, by CrownedSilverFox: THIRD_PARTY_LICENSES). False with `err`
/// for a model the file is not for.
bool zha_refs(const Geometry& g, std::vector<Visit>& visits, std::vector<float>& refs, std::string& err);

}  // namespace basalt::models::inkling2::oldgpu
