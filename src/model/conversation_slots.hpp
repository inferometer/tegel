// src/model/conversation_slots.hpp - several conversations in a runtime that works on one at a time: each slot is a
// Conversation of its own, which makes itself the current one before every call. A runtime of one slot needs none of this.
#pragma once

#include "model/conversation_session.hpp"

#include <memory>

namespace basalt::model {

/// What a runtime gives to hold several conversations: their positions, recurrent states and cells lie side by side, and
/// its Conversation works on the current one.
class ConversationSlots {
public:
    virtual ~ConversationSlots() = default;
    /// Makes conversation `slot` the current one, after the work queued for the one before; nothing of either is copied
    /// or lost. False leaves its reason in the Conversation's error().
    virtual bool select(int slot) = 0;
};

/// Conversation `slot` of `slots`, as a Conversation over `c`, the runtime's own; both outlive it. One thread at a time
/// calls the slots of a runtime.
std::unique_ptr<Conversation> conversation_slot(Conversation& c, ConversationSlots& slots, int slot);

}  // namespace basalt::model
