// src/models/museglimmer/oldgpu/model.hpp - the model on cards without FP4 tensor cores: a GGUF's matrices in the types the
// pack holds them in, a range of layers per card, the pack's DFlash 2 drafter, and the one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "model/window_prices.hpp"
#include "models/museglimmer/oldgpu/stage.hpp"
#include "models/museglimmer/oldgpu/tower.hpp"
#include "oldgpu/card_clock.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/dflash2.hpp"
#include "oldgpu/row_inputs.hpp"
#include "oldgpu/lent_cells.hpp"
#include "oldgpu/work_ahead.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::oldgpu {

class Model final : public model::LoadedModel, private model::Conversation {
public:
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    int checkpoint_rows() const override { return kLongChunk; }
    void reading(int64_t, bool rounded) override { long_ = rounded; }
    /// On two cards one thread queues the work of both, and would hold one up while it waits for the other's layers: a read
    /// ends at its short chunks there.
    void stop_when(std::function<bool()> stop) override {
        if (stages_.size() == 1) stages_.front()->stop_when(stop);
    }
    void no_logits() override { no_logits_ = true; }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override;
    bool logits(int row, std::vector<float>& out) override;
    bool likeliest(int row, int32_t& token) override;
    int window_rows() const override { return window_; }
    int lookup_rows() const override { return lookup_; }
    int window_shape(double* check, double* rest, int n) const override { return prices_.shape(check, rest, n); }
    bool keep(int64_t position) override;
    bool drafts() const override { return drafter_ != nullptr; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override;
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return cell_copies_.run(pieces, to_host); }
    model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    // Pictures and video (tower.hpp). A picture's cells take the tower's rows in place of their tokens' embeddings, after
    // the embedding's norm, at the plain positions of a text: a saved conversation needs nothing more than its cells.
    bool takes_pictures() const override { return tower_.opened(); }
    int32_t picture_token() const override { return std::max(pack_.geo.image_token, 0); }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    bool reads_video() const override { return tower_.opened(); }
    bool encode_video(const std::string& path, double fps, int max_frames, const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                      model::ImageGrid& grid, std::vector<double>& times) override;
    void pictures_done() override { end_region(); }
    void pictures(std::span<const model::PrefillImageSpan> spans) override { spans_ = spans; }
    const std::string& error() const override { return err_; }

    /// Where the first card ends, and how many of its layers keep their MLP in host memory.
    struct Cut {
        int first = 0, hosted = 0;
        bool draft = false;
    };
    /// The stages of a cut.
    std::vector<Stage::Setup> stages_of(const Cut& cut, const model::LoadRequest& req) const;
    /// The cut with the fewest MLPs in host memory, then the most on the first card; without the drafter only where nothing else
    /// makes room.
    bool choose(const model::LoadRequest& req, Cut& cut);
    /// The pack's drafter beside the stage with the head (null: as open() would take it, for its size).
    basalt::oldgpu::Dflash2::Setup drafter(int chunk, const Stage* last) const;
    /// The head's rows cover row `row` of the last feed().
    bool have_head(int row);
    /// --vision: the pack's tower, staged in RAM.
    bool open_pictures(const model::LoadRequest& req, int device);
    /// The tower's region of the first card for one frame, or null: then the CPU encodes it.
    uint8_t* region(uint64_t bytes);
    /// The region is free memory again.
    void end_region();
    /// The row of a picture's cell at `position` in the pictures a prompt carries, or null.
    const float* picture_row(int64_t position) const;

    static constexpr int kChunk = 512, kLongChunk = 2048;   ///< a prompt's rows at a time; more where matrices cross the bus for each
    // --row-inputs auto is oldgpu::own_row_inputs(): int16 passed this model's accuracy run (docs/oldgpu/TECHNIQUES.md, 46); int8 missed
    // the depth gate (first choice -0.40 points after 16,000 tokens).
    static constexpr int kLookup = 32;                      ///< a window of copies: the widest the server's draft policy prices, exact rows as every window

    /// What the drafter takes from a stage's layers; from the first of two cards by way of `slot`.
    Stage::Tap taps(const Stage& s, bool cores, int slot);
    /// The first of two cards' part of a feed, left for the second one in `slot`.
    bool first_part(const int32_t* tokens, int n, int64_t pos, bool cores, int slot, bool timed, bool pictures = false);
    /// While the second card has the window of `n` rows that ends at pos_: the block's next rows on the first card. `done`:
    /// the first card had computed the window ahead.
    bool go_ahead(int n, bool done);
    /// `token` is the text's at pos_: what became of the block's drafts up to there.
    void judge(int32_t token);

    /// A chunk's rows between the cards: the residual, then the next layer's input.
    struct Crossing {
        float* rows = nullptr;
        cudaEvent_t given = nullptr, taken = nullptr;
    };
    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int window_ = 1, lookup_ = 1, chunk_ = 0;      ///< a drafted window's rows, a copied one's, a prompt chunk's
    bool long_ = false;                           ///< the prompt tokens read together take the prompt arithmetic
    bool half_cores_ = false;                     ///< every card has FP16 tensor cores
    basalt::oldgpu::RowFile row_file_;            ///< the file's rounded matrices by class of type (--row-inputs auto)
    basalt::oldgpu::RowCards cards_;              ///< what the run's cards give rounded rows (--row-inputs)
    std::vector<std::unique_ptr<Stage>> stages_;
    std::unique_ptr<basalt::oldgpu::Dflash2> drafter_;
    Crossing crossing_[2];
    int64_t crossed_ = 0;
    int64_t pos_ = 0;
    int last_rows_ = 0;
    bool no_logits_ = false, unread_ = false;     ///< of the next prompt feed(); the last feed() left its last layer's rows out
    int head_row_ = 0, head_rows_ = 0;            ///< the rows of the last feed() whose logits are there
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back
    std::unique_ptr<GgufFile> tower_file_;     // the pack's projector, mapped: the CPU encoder reads its matrices there
    Tower tower_;
    basalt::oldgpu::LentCells region_;         // what the tower has of the first card while a request's pictures are read
    uint64_t tower_room_ = 0;                  // what the plan left free for it
    std::span<const model::PrefillImageSpan> spans_;
    // two cards and a drafter (work_ahead.hpp)
    basalt::oldgpu::WorkAhead plan_;
    /// The last block: its anchor at `pos`, then its drafts, each with its chance. Judged so far: `judged` of them.
    struct Block {
        int64_t pos = 0;
        std::vector<int32_t> tokens;
        std::vector<float> chance;
        size_t judged = 0;
        bool has(const int32_t* t, int n, int64_t at) const {
            return at >= pos && at - pos + n <= static_cast<int64_t>(tokens.size()) && std::equal(t, t + n, tokens.begin() + (at - pos));
        }
    } block_;
    /// Rows from `pos` on that the first card has computed, or is computing, for the next window.
    struct Ahead {
        int64_t pos = 0;
        std::vector<int32_t> tokens;
        int slot = 0;
    } ahead_;
    bool works_ahead_ = false;
    basalt::oldgpu::CardClock clocks_[2];         ///< of the last window on each card
    model::WindowPrices prices_;                  ///< timed at the load: window_shape()
    std::string err_;
};

}  // namespace basalt::models::museglimmer::oldgpu
