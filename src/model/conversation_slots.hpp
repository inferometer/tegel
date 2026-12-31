// src/model/conversation_slots.hpp - several conversations in a runtime that works on one at a time: each slot is a
// Conversation of its own, which makes itself the current one before every call. A runtime of one slot needs none of this.
#pragma once

#include "model/conversation_session.hpp"

#include <memory>
#include <span>

namespace basalt::model {

/// A conversation's part of a pass that holds several: its next `n` written tokens, a single row or a window of them.
struct SlotRows {
    int slot = 0;
    const int32_t* tokens = nullptr;
    int n = 0;
};

/// What a runtime gives to hold several conversations: their positions, recurrent states and cells lie side by side, and
/// its Conversation works on the current one.
class ConversationSlots {
public:
    virtual ~ConversationSlots() = default;
    /// Makes conversation `slot` the current one, after the work queued for the one before; nothing of either is copied
    /// or lost. False leaves its reason in the Conversation's error().
    virtual bool select(int slot) = 0;
    /// The rows a feed_slots() call takes in all; 0: the runtime decodes one conversation at a time.
    virtual int slots_rows() const { return 0; }
    /// The most rows one conversation brings to a feed_slots(); a longer window runs as its own feed().
    virtual int chat_rows() const { return 1; }
    /// Several conversations that write may also have their own longer windows, one after the other, where that gives more tokens a
    /// ms (ModelSession::batch_session_rows); false: they always share a pass.
    virtual bool windows_in_turn() const { return false; }
    /// Written tokens of distinct conversations in one pass through the weights, at most slots_rows() rows in all. Each
    /// conversation ends as after its own feed(tokens, n, false), with the same bits, and its slot's logits() are those of
    /// its rows until any of them is fed again. False with the Conversation's error().
    virtual bool feed_slots(std::span<const SlotRows> rows) {
        (void) rows;
        return false;
    }
};

/// Conversation `slot` of `slots`, as a Conversation over `c`, the runtime's own; both outlive it. One thread at a time
/// calls the slots of a runtime.
std::unique_ptr<Conversation> conversation_slot(Conversation& c, ConversationSlots& slots, int slot);

/// The session of conversation `slot`, over its conversation_slot() `view`: as make_conversation_session(), and its
/// decode_batch() sends the windows of several such sessions through feed_slots() where the runtime has one.
std::unique_ptr<ModelSession> make_slot_session(Conversation& view, ConversationSlots& slots, int slot, std::string kv);

}  // namespace basalt::model
