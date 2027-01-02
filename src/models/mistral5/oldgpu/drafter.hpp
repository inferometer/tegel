// src/models/mistral5/oldgpu/drafter.hpp - the DFlash 2 block drafter of --mtp FILE (src/oldgpu/dflash2.hpp) for this model: its file, the
// rows of the output matrix it scores with, and the positions its context holds.
//
// It lies on the helper card where there is one, else on the card with the last block, and reads what a few mixers and the
// output head read: the normed inputs that the model's streams give them. Those of another card's blocks cross in host memory.
// It proposes tokens of a list in its file and of the conversation itself. The model checks every draft, so none changes a reply.
#pragma once

#include "basalt/platform/mapped_file.hpp"
#include "models/mistral5/oldgpu/stage.hpp"
#include "oldgpu/block_pack.hpp"
#include "oldgpu/block_span.hpp"
#include "oldgpu/dflash2.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

class Drafter {
public:
    ~Drafter();
    /// Maps the file and checks it against the model.
    bool find(const std::string& path, const Pack& pack, std::string& err);
    /// What it takes on its card, with prompt chunks of up to `chunk` rows; `context_bytes`: its context's part of a saved state.
    bool need(int chunk, int64_t context, uint64_t& bytes, uint64_t& context_bytes, std::string& err);
    /// On card `device`, that of `last`, the stage with the last block, or its helper; `file`: the model's pack in host memory.
    bool open(const Stage& last, int device, const uint8_t* file, int chunk, int64_t context, bool half_cores, std::string& err);

    /// Stage::forward() on the first of two cards: its taps on their way to the other, in the exchange buffer `slot` (0 or 1).
    bool forward_first(Stage& s, int rows, int64_t pos, bool prompt, bool cores, int slot, std::string& err);
    /// Stage::forward() on the card with the last block, whose rows join the drafter's context. `slot`: the first card's; a
    /// drafter on the helper takes turns of its own.
    bool forward_last(Stage& s, int rows, int64_t pos, bool prompt, bool cores, int slot, std::string& err, bool stops = true);
    /// With no forward under way: Conversation::draft(), for the anchor at `pos`.
    bool draft(int32_t anchor, int64_t pos, int n, int32_t* ids, float* chance, int& made, std::string& err);
    /// Tokens of the conversation: it may propose those from now on.
    void note(const int32_t* tokens, int64_t n);

    /// The conversation's text is another one's, or not known to be the same.
    void forget();
    /// The context as a part of a state saved at `pos`: its cells, and where they begin; `aside`: a state that a chunk left
    /// behind, whose cells the next one takes.
    bool settle(std::string& err) { return drafter_.settle(err); }
    static constexpr size_t kStateHead = sizeof(int64_t);   ///< bytes of `head`, which a state has beside the cells
    CardState state(int64_t pos, bool aside, std::vector<uint8_t>& head) const;
    void restored(int64_t pos, const uint8_t* head);
    /// Names the file: a context goes with the weights that made it.
    const std::string& form() const { return form_; }

    int device() const { return device_; }
    int drafts() const { return drafter_.drafts(); }
    /// The positions a draft reads: of a longer prompt only the chunks that reach into the last ones need forward_first() and
    /// forward_last().
    int window() const { return block_.shape().window; }
    uint64_t bytes() const { return drafter_.bytes() + head_bytes_; }
    int listed() const { return listed_; }

private:
    static constexpr int kNoted = 4096;   ///< of the conversation's tokens beside the list
    basalt::oldgpu::Dflash2::Setup setup(int chunk, int64_t context) const;
    /// The list's rows of the output matrix, and room for the conversation's.
    bool head(std::string& err);
    /// Noted tokens that the list lacks take their rows' places, the oldest ones first.
    bool take_noted(std::string& err);
    Stage::Tap taps(int rows, int slot, cudaStream_t from);
    /// forward_last() with the drafter on the helper: every tap crosses.
    bool forward_apart(Stage& s, int rows, int64_t pos, bool prompt, bool cores, std::string& err);

    const Pack* pack_ = nullptr;
    const TensorRef* output_ = nullptr;
    platform::MappedFile map_;
    basalt::oldgpu::BlockPack block_;
    std::vector<int32_t> ids_;            ///< the tokens of the head's rows: the list, then the conversation's; below 0: none
    std::vector<int32_t> row_;            ///< by token, its row, or -1
    int listed_ = 0;
    int64_t noted_ = 0;                   ///< rows given to the conversation's tokens so far
    std::vector<int32_t> waiting_;        ///< noted tokens before the next draft
    std::string form_;

    basalt::oldgpu::Memory mem_;          // the head
    basalt::oldgpu::Dense dense_;
    basalt::oldgpu::Matrix head_;
    uint8_t *rows_ = nullptr, *rows_h_ = nullptr;   ///< the head's on the card, and the noted ones on their way there
    const uint8_t* file_ = nullptr;
    const Stage* last_ = nullptr;
    uint64_t head_bytes_ = 0;
    bool half_cores_ = false;
    int device_ = 0;
    bool apart_ = false;                  ///< on the helper, not on the last stage's card
    core::LeavingState* leaving_ = nullptr;   ///< the last stage's, or on the helper this one's own
    mutable core::LeavingState own_leaving_;
    cudaStream_t stream_ = nullptr;       ///< the last stage's, or apart from it one of its own
    cudaEvent_t given_[2] = {}, taken_[2] = {};   ///< apart: by slot, a forward's taps lie in host memory, and are read there
    int turn_ = 0;                        ///< apart: the next forward's slot
    int most_ = 0;                        ///< rows of a forward that join the context at most, its last ones
    bool asked_ = false;                  ///< apart: for a draft since the last rows came
    basalt::oldgpu::BlockSpan span_;
    basalt::oldgpu::Dflash2 drafter_;     // after what its callbacks read
};

}  // namespace basalt::models::mistral5::oldgpu
