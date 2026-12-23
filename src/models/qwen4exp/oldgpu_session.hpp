// src/models/qwen4exp/oldgpu_session.hpp - the old-GPU Qwen4 runtime behind the shared server.
#pragma once

#include "model/conversation_session.hpp"

namespace basalt::core {
class ModelFile;
struct ModelGeometry;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp::oldgpu {

/// Serves `c` until the server's input ends; returns the process exit code.
int serve(Options& o, core::ModelFile& file, const core::ModelGeometry& gm, model::Conversation& c);

}  // namespace basalt::models::qwen4exp::oldgpu
