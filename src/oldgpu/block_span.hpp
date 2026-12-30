// src/oldgpu/block_span.hpp - the positions of a conversation whose rows a block drafter's context holds (dflash2.hpp): a ring
// forgets the oldest ones, and a feed that gives the drafter no rows leaves a gap.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::oldgpu {

/// The context holds [from(), at()).
class BlockSpan {
public:
    /// `block`: the rows of a draft, which is written behind the context; `cells`: a ring's.
    void open(int block, int64_t cells) { block_ = block, cells_ = cells; }
    /// Rows [first, first + n) join. A window's rows all do: those that are dropped are written again before a draft reads them.
    void follow(int64_t first, int n) {
        if (first > at_ || first < from_) from_ = first;   // rows are missing before these, or none is held
        else from_ = std::min(first, held_from());
        at_ = first + n, brought_ = false;
    }
    /// Whether a block after the anchor at `position` has a context: it ends there, or a few dropped rows later, which the block
    /// writes over.
    bool drafts_at(int64_t position) const { return position <= at_ && position > from_ && at_ - position < block_; }
    /// The text from `from` on is another's.
    void forget(int64_t from) {
        brought_ = false;
        from_ = held_from();
        at_ = std::min(at_, std::max<int64_t>(from, 0));
        from_ = std::min(from_, at_);
    }
    /// The context came with a state taken back at `position`, which held it from `from` on.
    void restored(int64_t position, int64_t from) { at_ = position, from_ = std::min(from, position), brought_ = true; }
    bool brought() const { return brought_; }   ///< and no row has joined it since
    int64_t from() const { return from_; }
    int64_t at() const { return at_; }
    /// What a state saved at `position` says for restored(): the context's first position, or that it holds none.
    int64_t saved_from(int64_t position) const { return at_ < position ? std::numeric_limits<int64_t>::max() : held_from(); }

private:
    /// The first position whose cells are still its own: no later row and no draft's block took them.
    int64_t held_from() const { return std::max(from_, at_ + block_ - cells_); }
    int block_ = 1;
    int64_t cells_ = 0, from_ = 0, at_ = 0;
    bool brought_ = false;
};

}  // namespace basalt::oldgpu
