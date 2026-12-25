// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::program::serve {

/// Locks the RAM of a conversation's checkpoints, `state` bytes each and one more for a save, before a load gives the rest of the
/// RAM to its experts: as many as run_session takes when the load leaves no more than its reserve.
void hold_checkpoints(const CommonOptions& o, uint64_t state, int64_t context);

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started);

}  // namespace basalt::program::serve
