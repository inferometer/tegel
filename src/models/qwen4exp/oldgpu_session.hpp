// src/models/qwen4exp/oldgpu_session.hpp - the old-GPU Qwen4 runtime behind the shared server.
#pragma once

#include "model/conversation_slots.hpp"

namespace basalt::core {
class ModelFile;
struct ModelGeometry;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp::oldgpu {

/// Serves `c` until the server's input ends; returns the process exit code. `chats`: the conversations `slots` holds side by
/// side, each with a session of its own; 0: the one conversation that `c` is.
int serve(Options& o, core::ModelFile& file, const core::ModelGeometry& gm, model::Conversation& c, model::ConversationSlots& slots, int chats);

}  // namespace basalt::models::qwen4exp::oldgpu
