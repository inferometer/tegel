// src/models/qwen4exp/oldgpu_unread.hpp - prompt chunks nobody asks logits of: their rows leave the model's last layer at the
// keys and values (docs/oldgpu/TECHNIQUES.md, 47).
#pragma once

#include <utility>

namespace basalt::models::qwen4exp::oldgpu {

/// The model's last layer on the card that runs it, and what beside the logits needs more of it than its keys and values. A block
/// drafter does not: it reads the inputs of layers, and that of this one is computed as ever.
struct LastLayer {
    bool attention = false;     ///< a recurrent one leaves a state, which its whole work makes
    bool draft_layer = false;   ///< the model's own draft layer reads the residual behind it
    bool in_ram = false;        ///< with the K/V in RAM the card keeps the cells that the rows select
    bool can_end() const { return attention && !draft_layer && !in_ram; }
};

/// What Conversation::no_logits() said of a feed, from the call to the last question about the feed's rows.
class Unread {
public:
    void ask() { asked_ = true; }
    /// A feed begins: the call was for this one alone, whether it succeeds or not.
    bool take() {
        rows_ = false;
        return std::exchange(asked_, false);
    }
    /// The feed's rows go without logits, on this card and on those it hands them to.
    void begin(bool asked, bool long_prompt, const LastLayer& last) { rows_ = asked && long_prompt && last.can_end(); }
    void from(const Unread& before) { rows_ = before.rows_; }
    bool rows() const { return rows_; }

private:
    bool asked_ = false, rows_ = false;
};

}  // namespace basalt::models::qwen4exp::oldgpu
