// src/model/conversation_session.hpp - the served session of a runtime that holds one conversation: its position, the
// recurrent state at it and the cells below it. `Conversation` is what the session needs of that; tokens are drawn on
// the host.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_stream.hpp"
#include "basalt/model/adapter.hpp"
#include "model/host_sampler.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace basalt::model {

/// One layer's cells below a position: `shape` as a parked copy records them, with empty buffers, and where each buffer's
/// bytes lie on `device` (keys, values, their scales, the indexer's pooled rows).  A smaller position's bytes are the front
/// of a larger one's.
struct ConversationCells {
    struct Part {
        uint8_t* at = nullptr;
        size_t bytes = 0;
    };
    core::ConversationKv shape;
    std::array<Part, 5> parts;
    int device = -1;
};

/// A run of cells and its place in RAM. `device` below 0: the cells lie in RAM too.
struct CellPiece {
    int device = -1;
    uint8_t* card = nullptr;
    uint8_t* host = nullptr;
    size_t bytes = 0;
};

/// Where a loaded model's weights are, in bytes of its file.
struct WeightPlaces {
    uint64_t experts_vram = 0;
    uint64_t experts_ram = 0;    ///< held in RAM, copies of experts that are on a card included
    uint64_t experts_file = 0;   ///< read from the mapped file
    uint64_t trunk_host = 0;     ///< of the other weights, what no card holds; a lookup table is not among them
};

/// The error of a read that stop_when()'s question ended.
inline constexpr const char* kReadStopped = "the read was stopped";

/// Every call makes the devices it uses current itself. A call that returns false leaves its reason in error().
class Conversation {
public:
    virtual ~Conversation() = default;
    virtual int64_t vocab() const = 0;
    virtual int64_t max_context() const = 0;
    virtual int64_t position() const = 0;
    /// Back to position 0 with empty state.
    virtual bool reset() = 0;
    /// The tokens one feed() takes of a long prompt.
    virtual int feed_rows() const = 0;
    /// How many of the `left` prompt tokens still to read the next feed() takes.
    virtual int next_rows(int64_t left) const { return left < feed_rows() ? static_cast<int>(left) : feed_rows(); }
    /// Checkpoints inside a read are taken at multiples of so many tokens from where it began. A runtime whose feed_rows() follows
    /// the room on its cards names a multiple of all it may have: how much an edited chat reads again then follows the prompt alone.
    virtual int checkpoint_rows() const { return 1; }
    /// Where a prompt may be divided without a change of its bits: at multiples of so many tokens. More than 1 for a runtime with
    /// kernels that compute neighbouring rows together; it takes the number from those kernels.
    virtual int block_rows() const { return 1; }
    /// Whether a reply that a client sends back without its thinking takes long enough to read again that the idle engine
    /// should have read it: measured on the model.
    virtual bool gains_ahead() const { return false; }
    /// A piece of a prompt of at most so many tokens has the bits of single rows; a longer one may round its sums.
    static constexpr int kExactRows = 64;
    /// The next feed()s read `tokens` prompt tokens together: what a runtime chooses by a prompt's length goes by this, so
    /// that the output does not depend on feed_rows(). `rounded`: they belong to a piece of more than kExactRows tokens and take
    /// its arithmetic, all of them, also where few are left of it.
    virtual void reading(int64_t tokens, bool rounded) { (void) tokens; (void) rounded; }
    /// Those tokens, for a runtime that fetches what a feed() needs before it comes. They stay where they are until the next
    /// call, which names none when the read has ended, also early.
    virtual void coming(std::span<const int32_t> tokens) { (void) tokens; }
    /// Until the next call, which names none: a prompt's feed() may ask `stop` between its layers, from any of its threads. When
    /// that says yes, feed() or the settle() after it fails with the error kReadStopped, and the state is somewhere inside the chunk.
    virtual void stop_when(std::function<bool()> stop) { (void) stop; }
    /// logits() will be asked of no row of the next prompt feed(), and of that one alone. A runtime may then leave out what
    /// only logits() reads of its last layer; what a later token, a drafter or a saved state reads keeps its bits.
    virtual void no_logits() {}
    /// Runs `n` tokens from position() on, which moves past them. `prompt`: they are read, not decoded.
    virtual bool feed(const int32_t* tokens, int n, bool prompt) = 0;
    /// Waits for prompt tokens still being read behind feed().
    virtual bool settle() = 0;
    /// The logits after token `row` of the last feed(), whose work has settled.
    virtual bool logits(int row, std::vector<float>& out) = 0;
    /// The likeliest token after token `row` of the last feed(), the lowest among equals, for a runtime that finds it without
    /// the logits on the host; -1 where it does not.
    virtual bool likeliest(int row, int32_t& token) { (void) row; token = -1; return true; }
    /// The same for its `n` likeliest tokens, or more of them; an empty list where it does not find them. With a
    /// `temperature` above 0 the list has its sums.
    virtual bool shortlist(int row, int n, float temperature, ShortList& out) { (void) row; (void) n; (void) temperature; out = {}; return true; }
    /// The most tokens a decoded feed() takes of which keep() can drop some; 1 without windows.
    virtual int window_rows() const { return 1; }
    /// ModelSession::every_window_to().
    virtual int every_window_to() const { return 0; }
    /// ModelSession::window_shape().
    virtual int window_shape(double*, double*, int) const { return 0; }
    /// The same for a feed() whose tokens are copies of the conversation, which need no drafter: at least window_rows(). A runtime
    /// whose further rows cost little takes more of them, and the server weighs each window's length by the times it measures.
    virtual int lookup_rows() const { return window_rows(); }
    /// The windows above window_rows() are read as a prompt is: the server offers them only to a copy that has held.
    virtual bool lookup_held() const { return false; }
    /// Drops the tokens from `position` on, all of them of the last decoded feed() but not its first.
    virtual bool keep(int64_t position) { return position == this->position(); }
    /// After a feed() of more than window_rows() tokens: keep(), also at the feed's end, with the last kept token computed
    /// again in the bits of single rows. That token is then row 0 of logits(), and the rows before it are gone. The token
    /// behind a copy is no copy: it is chosen from this row. It may be called again for an earlier position.
    virtual bool keep_exact(int64_t position) { return keep(position); }
    /// Whether draft() has a drafter behind it.
    virtual bool drafts() const { return false; }
    /// Up to `n` tokens expected after `anchor`, the token at position(), each with its estimated chance to be right; `need`
    /// (made, n) says from the chances so far whether another is worth making. `made` is 0 where the drafter lacks what it
    /// reads. A draft never changes the output, only how much of a window keep() leaves.
    virtual bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) {
        (void) anchor; (void) n; (void) need; (void) ids; (void) chance;
        made = 0;
        return true;
    }
    /// The tokens below a position the state is about to be restored at, for a runtime that reads them again.
    virtual void set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; }
    /// The recurrent state's memory; after it was written over, restored() names its position.
    virtual void running_state(core::RunningState& s) const = 0;
    virtual void restored(int64_t position) = 0;
    /// Before running_state() is read for a save: what the runtime holds back of it joins it. False with error().
    virtual bool saving() { return true; }
    /// After restored(): the bytes that running_state() gave as RunningState::head for that state.
    virtual void restored_head(const uint8_t* head) { (void) head; }
    /// Words for what running_state() depends on beside the model and its size: a state on disk of other words is not read.
    virtual std::string state_form() const { return {}; }
    /// Whether feed() can leave a copy of the recurrent state behind, so that a checkpoint inside a prompt need not settle():
    /// aside() asks for it at the end of the next one, and aside_state() gives it from the feed() after that on, until the
    /// next copy.
    virtual bool sets_aside() const { return false; }
    virtual void aside() {}
    virtual void aside_state(core::RunningState& s) const { (void) s; }
    /// Copies it keeps at once, 1 or 2. With two, checkpoints at two chunk ends in a row are both taken: `copy` names the
    /// one aside() fills and aside_state() gives, and the other is on its way to its checkpoint meanwhile.
    virtual int aside_copies() const { return 1; }
    virtual void aside(int copy) { (void) copy; aside(); }
    virtual void aside_state(int copy, core::RunningState& s) const { (void) copy; aside_state(s); }
    /// The layers' cells below `positions`; none for a runtime whose conversations cannot be parked.
    virtual std::vector<ConversationCells> cells(int64_t positions) const { (void) positions; return {}; }
    /// Room for the cells below `positions` on every card, before a restore writes them or a request computes them: nothing
    /// of the conversation moves. False with error(); refused() then says whether only the room was lacking.
    virtual bool hold(int64_t positions) { (void) positions; return true; }
    /// The last hold() failed for lack of room alone and left the conversation as it was: the request ends, the engine serves on.
    virtual bool refused() const { return false; }
    /// The room of the cells past `positions` goes where another conversation of the runtime can take it (0: this one left
    /// the card). A runtime of one conversation gives room back by its own rule.
    virtual void trim(int64_t positions) { (void) positions; }
    /// The positions behind one pooled row of cells().
    virtual int64_t pooled_cells() const { return 1; }
    /// Copies `bytes` between host memory and a part of cells() on `device`, after the work queued there; the bytes have
    /// landed when it returns. Several threads may call it at once.
    virtual bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
        (void) device; (void) to; (void) from; (void) bytes; (void) to_host;
        return false;
    }
    /// The same for many pieces at once: a whole conversation on its way to RAM (`to_host`) or back.
    virtual bool move_cells(std::span<const CellPiece> pieces, bool to_host) {
        for (const CellPiece& p : pieces)
            if (!copy_cells(p.device, to_host ? p.host : p.card, to_host ? p.card : p.host, p.bytes, to_host)) return false;
        return true;
    }
    /// Whether the runtime reads pictures: then the calls below have bodies. A call that fails leaves its reason in error().
    virtual bool takes_pictures() const { return false; }
    /// The token a picture's positions hold in a prompt: what a feed() finds there where no ids were given for them.
    virtual int32_t picture_token() const { return -1; }
    /// ModelSession::encode_image().
    virtual bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) {
        (void) data; (void) bytes; (void) rows; (void) n_rows; (void) grid;
        return false;
    }
    /// ModelSession::reads_patches() and encode_patches(), which let the server send video.
    virtual bool reads_patches() const { return false; }
    virtual bool encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
        (void) patches; (void) w; (void) h; (void) rows;
        return false;
    }
    /// ModelSession::reads_video() and encode_video(), for a model that reads a video file through its own processor.
    virtual bool reads_video() const { return false; }
    virtual bool encode_video(const std::string& path, double fps, int max_frames, const std::function<bool(const std::vector<float>& rows, int n)>& group,
                              int& groups, ImageGrid& grid, std::vector<double>& times) {
        (void) path; (void) fps; (void) max_frames; (void) group; (void) groups; (void) grid; (void) times;
        return false;
    }
    /// A request's pictures are encoded: the encoder gives back what it borrowed.
    virtual void pictures_done() {}
    /// Until the next call, which names none: the prompt feed()s find these pictures' rows at their positions, ascending, and
    /// take each row in place of its token's embedding. The rows stay where they are meanwhile. A picture stays part of the
    /// conversation (its grid places the positions after it) until a reset() or a feed() below its start.
    virtual void pictures(std::span<const PrefillImageSpan> spans) { (void) spans; }
    /// ModelSession::weights_in_file().
    virtual uint64_t weights_in_file() const { return 0; }
    virtual ModelSession::ExpertCounts expert_counts() const = 0;
    virtual std::vector<ModelSession::CardExperts> card_experts() const = 0;
    /// ModelSession::off_card_expert_share(): the share of the routed experts no card has a place for.
    virtual double off_card_expert_share() const { return 0.0; }
    /// ModelSession::draft_gain().
    virtual double draft_gain() const { return 0.0; }
    virtual std::vector<ModelSession::CardKv> card_kv() const = 0;
    virtual WeightPlaces weight_places() const = 0;
    virtual const std::string& error() const = 0;
    /// What two cards do together: "peer", or "split:A/B", where A of the B parts that --gpu-share counts are the first card's.
    const std::string& two_cards() const { return two_cards_; }
    /// The options in force that round more than the exact form, by their flags' names with commas between: a client that
    /// measures one reads here whether it took effect.
    const std::string& rounding() const { return rounding_; }

protected:
    std::string two_cards_;   ///< set at the load, empty for one card
    std::string rounding_;    ///< set at the load, empty for the exact form
};

/// sample_host's pick after token `row` of the last feed() without its logits on the host; -1 where it takes them.
bool draw_short(Conversation& c, int row, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token, std::string& err);

/// A session over `c`, which outlives it. `kv`: the KV format's name for the start line.
std::unique_ptr<ModelSession> make_conversation_session(Conversation& c, std::string kv);

}  // namespace basalt::model
