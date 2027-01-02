// src/oldgpu/experts.hpp - a card's share of the routed experts: the most used ones resident, a
// prompt's others streamed through staging buffers, the rest computed by the CPU. Card and CPU give the same bits, and
// a long chunk runs on the card alone, so where an expert runs never shows in the output. The experts off the card are
// held in page-locked RAM, as many as fit, and half the room left keeps copies of residents; a resident without one goes
// back to RAM when it is replaced, into the place of the expert that replaced it. A helper card, if there is one, holds the
// next most used and computes those and its share of a prompt's others. The buffers that only a long chunk needs lie in the
// last places of each card, whose experts keep their copies in RAM and leave the card for that chunk. Behind those lie the
// places whose memory the main card's K/V takes as the conversation grows (growing_kv.hpp).
#pragma once

#include "basalt/core/expert_heat.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/ram_load.hpp"
#include "oldgpu/expert_side.hpp"
#include "oldgpu/host_share.hpp"
#include "oldgpu/miss_share.hpp"
#include "oldgpu/ram_experts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

class RoutedExperts {
public:
    static constexpr int kRing = 8, kLongRing = 16;   ///< parts of a card's upload ring
    struct Setup {
        const ExpertModel* model = nullptr;                  ///< this card's layers of routed experts, or null without any
        const uint8_t* blobs = nullptr;                      ///< the pack's experts section, mapped
        core::FileRange file;                                ///< the same section
        uint64_t most_ram = UINT64_MAX;                      ///< bytes hold() takes at most
        bool rounds = true;                                  ///< false: some card of the run lacks the rounded products
        bool all_layers = false;                             ///< no other stage has yet to load experts
        bool divided = false;                                ///< another card has a part of the layers
        const char* log = "basalt";
        int max_rows = 0;
        int own_rows = 0;                                    ///< chunks of more rows borrow places (ready); 0: none does
        uint64_t lent_bytes = 0;                             ///< what the owner's buffers for such a chunk take on the main card (lent)
        uint64_t picture_bytes = 0;                          ///< what the owner's picture encoder may borrow of the main card at most (lend_pictures; the experts of those places keep a copy in RAM); 0: it has none
        bool full_chunks = false;                            ///< the context holds more than one chunk of max_rows
        double half_life = core::ExpertHeat::kHalfLife;      ///< tokens in which a use of an expert loses half its weight
        /// What a use by a prompt's row counts beside a written token's. A read leaves its experts with hundreds of uses, and
        /// one the reply misses needs 1.5 times a resident's: under 1, a reply's own experts get on the card while it is written.
        double prompt_use = 1.0;
        /// By layer, how often a token passes it; empty: once each. Experts of layers that differ in it take none of each other's
        /// places. A read streams an expert off the card once a pass, so places that a reply moved from the looped layers to the
        /// others made the next read longer.
        std::vector<int> passes;
        int device = 0;
        int helper = -1;                                     ///< the helper card
        std::vector<std::pair<int32_t, int32_t>> ranked;     ///< (layer here, expert), most used first, every pair
        cudaStream_t stream = nullptr;                       ///< the stage's
        int ring = 0;                                        ///< the main card's upload ring has at most so many parts; 0: as many as suit it
        /// Parts of a card's upload ring in a long chunk when it computes its layers alone; 0: kRing. More of them, in lent places,
        /// where the rest of a layer lasts longer than the link needs to fill the usual ring (read_ahead).
        int long_ring = 0;
        uint64_t later_bytes = 0;                            ///< what the owner still takes on the main card after fill()
        uint64_t helper_later_bytes = 0;                     ///< and on the helper
        core::PooledKv* kv = nullptr;                        ///< the main card's K/V, which grows into the experts' places (hold_kv); it outlives them
        core::SharedKvPool* kv_pool = nullptr;
        int64_t kv_positions = 0;                            ///< that it backs at the full context
        std::vector<core::PooledKv*> more_kv;                ///< further conversations' K/Vs of the same pool and positions, each grown through hold_kv(.., kv)
        bool kv_whole = true;                                ///< back the K/V whole at start when it fits beside every expert; false with several conversations whose K/V shares one growth (deal_room)
        double cpu_share = -1.0;                             ///< --prefill-cpu-share; below 0: by the measured times
        double link[2] = {0.0, 0.0};                         ///< bytes a second from the host to the main card and the helper (link_rate); 0: fill() times it
    };
    ~RoutedExperts() { close(); }
    /// Waits for the cards' work and frees everything. An owner calls it before its stream and the memory it gave run() go.
    void close();

    /// Device bytes on card `i`, the main card, then the helper: open()'s, and what long chunks borrow, which fill() finds room for.
    static uint64_t bytes(const Setup& s, size_t i);
    /// What long chunks borrow of the experts' places on card `i`.
    static uint64_t borrowed(const Setup& s, size_t i);
    /// How many experts of the ranking, from the `first` on, have places in `room` bytes of a card, and what those take.
    static void places(const Setup& s, int64_t first, int64_t room, int64_t& n, uint64_t& bytes);
    /// The staging buffers; the resident experts come after everything else has its memory (fill).
    bool open(const Setup& s, std::string& err);
    /// Loads the first experts of the ranking into what the card has free beyond `keep_free` bytes.
    bool fill(uint64_t keep_free, std::string& err);

    /// Reads the experts off the cards, then the coldest residents, into page-locked RAM, as many as leave the RAM reserve free.
    bool hold(std::string& err);

    /// Before anything of a chunk of `rows` rows, with no work on the stage's streams. A chunk over own_rows rows has its
    /// buffers, `bytes` of the owner's (Setup::lent_bytes at most), in the last places of every card: their experts leave the
    /// card, and lent() is the owner's memory. The buffers end where the longest chunk's do, so a chunk that needs less
    /// leaves the places before them their experts. A shorter one, or a decoded row, gives the places back, empty, and the
    /// experts used next take them.
    /// `ring`: the upload ring's parts beside a side's own for this chunk (-1: all it has); with fewer the loan begins
    /// later (ExpertSide::loan).
    bool ready(int rows, uint64_t bytes, std::string& err, int ring = -1);
    uint8_t* lent() const { return lent_at_ + lent_begin_; }
    /// The main card's last places for a picture encoder, at least `bytes`, with no work on the stage's streams: their experts
    /// leave the card as a long chunk's do, and the next ready() gives the places back, empty. Null without `err`: they are too
    /// few, and nothing has moved.
    uint8_t* lend_pictures(uint64_t bytes, std::string& err);
    /// The most lend_pictures() gives: Setup::picture_bytes or more, or less when the main card has fewer places; 0: none.
    uint64_t picture_room() const { return picture_at_ != nullptr ? picture_room_ : 0; }
    /// The places that long chunks borrow, on every card.
    int64_t lendable() const;
    /// The places that stay when the K/V backs the whole context: with several conversations, when they hold that much together.
    int64_t steady() const { return slots_ - (sides_.empty() ? 0 : taken_most_); }

    /// Room in the K/V for the first `positions` positions, with no work on the stage's stream; the main card's last places
    /// give way for it. `give_back`: they return where a conversation before was far longer. After a failure `refused` says
    /// whether only the room was lacking and everything is as it was. `kv`: another conversation's K/V of the same pool
    /// and the same caches (one of Setup::more_kv); null is Setup::kv. All of them together take no
    /// more places than one K/V of the whole context: past that a growth is refused.
    /// `left`: with give_back, whatever it has past `positions` goes, not only from two steps on: its conversation left the card.
    bool hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, core::PooledKv* kv = nullptr, bool left = false);
    /// Whether hold_kv() has anything to do.
    bool moves_kv(int64_t positions, bool give_back, const core::PooledKv* kv = nullptr, bool left = false) const;

    /// Before a forward's layers, with no work on the stage's stream: the experts decoded tokens missed that are now
    /// used more than residents start on their way into the tier. A prompt waits for them. `rounded`: the calls' (Call).
    bool begin(bool prompt, bool rounded, std::string& err);
    /// Before a layer runs a second time in one forward: waits for the experts that took places or went back to RAM since.
    bool settle(std::string& err) { return !moved_ || settle_arrivals(err); }
    /// After its layers.
    void end(int rows) {
        if (!uncounted_) heat_.advance(rows);
    }
    /// While on, decoded rows run as ever and leave nothing behind them: no use of an expert is counted (the heat, lookups()
    /// and hits()), no expert they missed is noted, so none changes its place, and the tokens' clock stands. For rows that are
    /// no part of a conversation: a timing at the start (side_ways.hpp). What the cards and the CPU took still corrects the
    /// measured rates, which are the machine's and no conversation's. Prompts are not for it.
    void uncounted(bool on) { uncounted_ = on; }

    /// A long prompt chunk uses most of a layer's experts: the likeliest of those off the card start on their way up while
    /// the layer's other work runs. The next run() is this layer's.
    bool read_ahead(int layer, int rows, std::string& err);

    /// One layer's rows. `ids`, `host_x` and `off` are page-locked memory the cards' queued work no longer touches.
    struct Call {
        int layer = 0, rows = 0;
        bool prompt = false;
        bool rounded = false;              ///< from the model: rows of a prompt over 64 tokens, however few are in this call; all their experts run on the cards
        const int32_t* ids = nullptr;      ///< [rows][n_used]
        const float* x = nullptr;          ///< [rows][n_latent] on the card
        const float* host_x = nullptr;     ///< the same rows
        float* out = nullptr;              ///< [rows * n_used][n_latent] on the card
        float* host_out = nullptr;         ///< the same shape, for the pairs `off` the card
        uint8_t* off = nullptr;            ///< [rows * n_used]
    };
    /// On return the CPU's pairs are in host_out, and the stream computes or waits for the cards'.
    bool run(const Call& c, std::string& err);

    /// The places now.
    int64_t slots() const { return slots_ - taken_; }
    int64_t total() const { return static_cast<int64_t>(n_layers_) * n_expert_; }
    int64_t bytes() const {
        int64_t n = 0;
        for (const auto& s : sides_) n += s->card.bytes();
        return n;
    }
    const std::vector<std::unique_ptr<ExpertSide>>& sides() const { return sides_; }
    /// Of the experts hold() read into RAM, copies of residents included, and of those that are neither there nor on a card.
    uint64_t held_bytes() const { return held_bytes_; }
    uint64_t in_file_bytes() const;
    int64_t lookups() const { return lookups_; }
    int64_t hits() const { return hits_; }
    /// Experts that have taken a place on a card since the start: a decoded step in which the count rose did more than a token's work.
    int64_t arrivals() const { return arrivals_; }

private:
    /// A side for each card.
    static std::vector<ExpertSide::Setup> sides_of(const Setup& s);
    using Group = ExpertSide::Group;
    uint8_t* set_apart(int device, uint64_t bytes, std::string& err);
    /// The place after side i's last.
    int64_t end_of(size_t i) const { return i + 1 < sides_.size() ? sides_[i + 1]->first : slots_; }
    /// Whether an expert in the place keeps its copy in RAM, as the place may be lent or taken.
    bool lendable(int32_t slot) const { const ExpertSide& s = side_of(slot); return slot >= std::min(s.lent_from, s.picture_from); }
    ExpertSide& side_of(int32_t slot) const { return *sides_[sides_.size() > 1 && slot >= sides_[1]->first ? 1 : 0]; }
    bool holds(int32_t slot) const { const ExpertSide& s = side_of(slot); return s.card.holds(slot - s.first); }
    uint8_t* on_card(int32_t slot) const { ExpertSide& s = side_of(slot); return s.card.place(slot - s.first); }
    /// Divides a prompt's experts off the cards: a side keeps what read_ahead sent it, and the rest evens the uploads out.
    std::vector<std::vector<Group>> deal(std::vector<Group> coming, int layer, int rows) const;
    /// Takes out of a long feed's experts off the cards those the CPU computes with the card's integers while the link
    /// brings the others: the ones with the fewest rows, as many as the times of the last layers make worth it. `experts`:
    /// all the layer uses.
    std::vector<Group> beside(std::vector<Group>& coming, int layer, int chunk_rows, int64_t experts);
    /// The cards' times for the last layer's products, for its chunk's share.
    void time_cards();
    /// Divides what a layer misses while decoding, the CPU's remaining in `missed`: a card takes as many as its link brings
    /// while the CPU computes the others.
    std::vector<std::vector<Group>> share(int layer, std::vector<Group>& missed);
    /// How long begin()'s uploads still have a side's link: they went first.
    double uploads_us(size_t i, int layer) const { return sides_[i]->card.uploads().under_way() * share_[i].link_us()[static_cast<size_t>(layer)]; }
    /// What else a chunk's layer brings over a side's link, in experts: the helper's rows, or its results on the main card.
    /// Those of a short chunk come through host memory, and are few.
    double beside_uploads(size_t side, int layer, int rows) const {
        if (rows <= kSharedRows) return 0.0;
        return (side == 0 ? static_cast<double>(landed_) : static_cast<double>(rows)) * s_.model->shape().n_in * 4 / static_cast<double>(size(layer).bytes);
    }
    /// The groups' products on a side, timed where the layer is.
    bool launch(ExpertSide& side, const ExpertSide::Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, bool ram_form, std::string& err);
    /// What a side sent ahead, then its other groups, each part's products behind its copy.
    bool stream_missing(ExpertSide& side, const Call& c, const ExpertSide::Rows& rows, std::vector<Group>& g, std::string& err);
    std::vector<core::ExpertCard::Stay> stay(const ExpertSide& side, int layer, const std::vector<Group>& g, const std::vector<size_t>& at);
    /// Waits for the copies of stay().
    bool settle_arrivals(std::string& err);
    /// Puts the cards' experts into the form that the coming products read.
    /// The products of the experts `g` in `places` of the side's card, each read in the form it lies in there.
    bool launch_held(ExpertSide& side, const ExpertSide::Rows& rows, bool prompt, std::vector<Group>& g, const std::vector<const uint8_t*>& blobs,
                     const std::vector<int32_t>& places, std::string& err);
    /// Takes note of begin()'s uploads that have landed; `wait`: of all of them.
    bool land(bool wait, std::string& err);
    size_t key(int layer, int expert) const { return static_cast<size_t>(layer) * static_cast<size_t>(n_expert_) + static_cast<size_t>(expert); }
    const ExpertLayer& layout(int layer) const { return s_.model->shape().layers[static_cast<size_t>(layer)]; }
    core::ExpertSize size(int layer) const { return {layout(layer).bytes, layout(layer).tail, s_.model->ram_form(layer)}; }
    core::ExpertSize size_of(size_t key) const { return size(static_cast<int>(key / static_cast<size_t>(n_expert_))); }
    /// Of the expert in a place, nothing's for an empty one.
    core::ExpertSize size_in(int32_t slot) const { const size_t k = owner_[static_cast<size_t>(slot)]; return k == kNobody ? core::ExpertSize{} : size_of(k); }
    const uint8_t* in_file(int layer, int expert) const { return s_.blobs + layout(layer).file_at + static_cast<uint64_t>(expert) * layout(layer).bytes; }
    const uint8_t* blob(int layer, int expert) const { return blobs_[key(layer, expert)]; }
    RamPlaces::Expert named(size_t key) const { return {static_cast<int32_t>(key / static_cast<size_t>(n_expert_)), static_cast<int32_t>(key % static_cast<size_t>(n_expert_))}; }
    bool in_ram(size_t key) const { return ram_.find(named(key).first, named(key).second) != nullptr; }
    /// The expert's place in RAM is empty from now on.
    void leave_ram(size_t key);
    /// Puts what RAM holds, just read from the file, into the experts' forms.
    void to_ram_forms();
    /// Available memory that copies of residents leave: 9 GiB to stay free, and 2 for what a run takes after hold().
    static constexpr uint64_t kFreeBesideCopies = uint64_t{11} << 30;
    static constexpr int kLeastRing = kRing / 2;     ///< parts of the upload ring on a card that lacks room for more
    /// What long chunks borrow on a card with the ring that fill() left it.
    uint64_t lent_on(size_t i) const;
    static constexpr uint8_t kByStream = 1, kByUpload = 2;   ///< arriving_
    static constexpr int kAheadRows = 512;
    static constexpr int kStreamPairs = 6;       ///< a prompt's expert with fewer pairs costs less on the CPU than its copy
    static constexpr int kSharedRows = 64;       ///< without longer chunks no prompt needs the rounded products

    core::ExpertCard::Source source(int layer, int expert) const { return {expert, blob(layer, expert), in_ram(key(layer, expert))}; }

    Setup s_;
    int n_layers_ = 0, n_expert_ = 0, k_ = 0;
    core::ExpertHeat heat_;
    std::vector<std::unique_ptr<ExpertSide>> sides_;   ///< the main card, then the helper
    std::vector<MissShare> share_;               ///< by side
    HostShares host_share_;                      ///< of a long feed's experts off the cards
    int timed_rows_ = 0;                         ///< the chunk's of the layer whose products the cards' clocks have; 0: none
    unsigned clocked_ = 0;                       ///< layers that could have been timed
    int ahead_ = -1, ahead_rows_ = -1;           ///< experts the links took of the last layer by that share (-1: no share), and its chunk's rows
    bool rounds_ = false;                        ///< long chunks take the rounded products
    bool feed_ram_form_ = false;                 ///< this feed's uploaded experts lie in RAM's form on the card
    int64_t slots_ = 0;                          ///< every card's places, the main card's first, those the K/V has taken included
    int64_t taken_ = 0, taken_most_ = 0;         ///< the places the K/V has now, and at the full context
    int64_t kv_floor_ = 0;                       ///< the main card's bytes of places that no K/V takes
    enum class Loan { None, Chunk, Pictures };
    /// Gives the last places to a long chunk's buffers of `need` bytes or to the picture encoder, or back to the experts.
    bool lend(Loan to, uint64_t need, int ring, std::string& err);
    Loan loan_ = Loan::None;                     ///< since the last ready() or lend_pictures()
    uint64_t lent_now_ = 0;                      ///< bytes of the owner's buffers while a chunk has the loan
    uint8_t* picture_at_ = nullptr;              ///< the encoder's memory while it has the loan, and its bytes; null: too few places
    uint64_t picture_room_ = 0;
    int ring_now_ = -1;                          ///< the ring's parts the loan was asked with
    uint64_t lent_begin_ = 0;                    ///< where the owner's memory of this loan begins, from lent_at_
    uint8_t* lent_at_ = nullptr;                 ///< the owner's, of the longest chunk
    static constexpr uint64_t kLentGap = core::ExpertCache::kReadPast;   ///< before the buffers, zeros: the last loads of the place before read them
    std::vector<std::pair<int, void*>> apart_;   ///< long chunks' memory on a card with room for it beside every expert, or for too few experts to lend
    size_t landed_ = 0;                          ///< pairs a helper computed of the last long chunk's layer
    std::vector<int8_t> sent_;                   ///< by expert of the layer read ahead: the side it is on its way to, or -1
    std::vector<int32_t> ram_ids_, file_ids_;    ///< the CPU's pairs
    std::vector<std::pair<int, int>> missed_;    ///< by decoded tokens since begin()
    int64_t lookups_ = 0, hits_ = 0, arrivals_ = 0;

    RamExperts ram_;
    uint64_t held_bytes_ = 0;
    std::vector<const uint8_t*> blobs_;          ///< by expert: its bytes in host memory
    std::vector<uint8_t> arriving_;              ///< by expert: a copy into its RAM place is queued, an upload's `keep` (kByUpload) or another
    bool moved_ = false;                         ///< experts are on their way into places or RAM
    bool uncounted_ = false;                     ///< uncounted()
    std::vector<size_t> owner_;                  ///< by slot
    struct Landing {
        int32_t slot;
        size_t in, out;
    };
    static constexpr size_t kNobody = SIZE_MAX;
    std::vector<Landing> landing_;               ///< uploads whose expert `in` is still read from its RAM place while `out`, if there is one, goes to another
};

}  // namespace basalt::oldgpu
