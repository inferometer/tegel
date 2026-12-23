// src/model/conversation_session.hpp - the served session of a runtime that holds one conversation: its position, the
// recurrent state at it and the cells below it. `Conversation` is what the session needs of that; tokens are drawn on
// the host.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::model {

/// Every call makes the devices it uses current itself. A call that returns false leaves its reason in error().
class Conversation {
public:
    virtual ~Conversation() = default;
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
    /// The logits after token `row` of the last feed(), whose work has settled.
    virtual bool logits(int row, std::vector<float>& out) = 0;
    /// The tokens below a position the state is about to be restored at, for a runtime that reads them again.
    virtual void set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; }
    /// The recurrent state's memory; after it was written over, restored() names its position.
    virtual void running_state(core::RunningState& s) const = 0;
    virtual void restored(int64_t position) = 0;
    virtual ModelSession::ExpertCounts expert_counts() const = 0;
    virtual std::vector<ModelSession::CardExperts> card_experts() const = 0;
    virtual std::vector<ModelSession::CardKv> card_kv() const = 0;
    virtual const std::string& error() const = 0;
};

/// A session over `c`, which outlives it. `kv`: the KV format's name for the start line.
std::unique_ptr<ModelSession> make_conversation_session(Conversation& c, std::string kv);

}  // namespace basalt::model
