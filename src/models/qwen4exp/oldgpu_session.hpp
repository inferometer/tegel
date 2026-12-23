// src/models/qwen4exp/oldgpu_session.hpp - the old-GPU Qwen4 runtime behind the shared server.
//
// The runtime holds one conversation: its position, the recurrent state at it, and the cells below it. `Conversation` is
// what the session needs of that.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {
class ModelFile;
struct ModelGeometry;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp::oldgpu {

class Conversation {
public:
    virtual ~Conversation() = default;
    virtual int device() const = 0;
    virtual int64_t vocab() const = 0;
    virtual int64_t max_context() const = 0;
    virtual int64_t position() const = 0;
    /// Back to position 0 with empty state.
    virtual bool reset() = 0;
    /// The most tokens one feed() takes.
    virtual int feed_rows() const = 0;
    /// Runs `n` tokens from position() on, which moves past them. `prompt`: they are read, not decoded.
    virtual bool feed(const int32_t* tokens, int n, bool prompt) = 0;
    /// Waits for prompt tokens still being read behind feed().
    virtual bool settle() = 0;
    /// The most tokens a decoded feed() takes of which keep() can drop some; 1 without windows.
    virtual int window_rows() const = 0;
    /// Drops the tokens from `position` on, all of them of the last window but not its first.
    virtual bool keep(int64_t position) = 0;
    /// Whether draft() has a drafter behind it.
    virtual bool drafts() const = 0;
    /// Up to `n` tokens expected after `anchor`, the token at position(), each with its estimated chance to be right; `need`
    /// (index, count) says from the chances so far whether another is worth making. `made` is 0 where the drafter lacks what
    /// it reads. A draft never changes the output, only how much of a window keep() leaves.
    virtual bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) = 0;
    /// Computes the logits after each of the last `rows` tokens fed, and the likeliest token of each into `best`.
    virtual bool logits(int rows, int32_t* best) = 0;
    /// Those logits in host memory, [rows][vocab()], until the next feed(); null on an error. Greedy decoding needs none.
    virtual const float* host_logits() = 0;
    /// The tokens below a position the state is about to be restored at.
    virtual void set_history(const int32_t* tokens, int64_t n) = 0;
    /// The recurrent state's memory; after it was written over, restored() names its position.
    virtual void running_state(core::RunningState& s) const = 0;
    virtual void restored(int64_t position) = 0;
    virtual model::ModelSession::ExpertCounts expert_counts() const = 0;
    virtual std::vector<model::ModelSession::CardExperts> card_experts() const = 0;
    virtual std::vector<model::ModelSession::CardKv> card_kv() const = 0;
    virtual const std::string& error() const = 0;
};

/// Serves `c` until the server's input ends; returns the process exit code.
int serve(Options& o, core::ModelFile& file, const core::ModelGeometry& gm, Conversation& c);

}  // namespace basalt::models::qwen4exp::oldgpu
