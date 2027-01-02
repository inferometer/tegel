// src/oldgpu/expert_side.hpp - a card that computes routed experts: its places and upload ring, and the
// products. The main card's results stay where the sum reads them; a helper's rows come from host memory and its results
// go back there.
#pragma once

#include "basalt/core/expert_card.hpp"
#include "oldgpu/card_clock.hpp"
#include "oldgpu/expert_product.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::oldgpu {

class ExpertSide {
public:
    struct Setup {
        const ExpertModel* model = nullptr;
        int max_rows = 0;
        int own_rows = 0;                        ///< longer chunks have their buffers in memory lent to them
        int device = 0;
        int reader = 0;                          ///< the main card
        cudaStream_t stream = nullptr;           ///< the main card's; a helper makes its own
        bool helper = false;
        bool rounds = false;                     ///< long chunks take the rounded products
        int parts = 0;                           ///< of the upload ring, a long chunk's
    };
    struct Group {                               ///< an expert's pairs
        int expert = 0;
        std::vector<int32_t> pairs;
    };
    /// A layer's rows and where its pairs' results go, on the main card and in page-locked memory every card reads.
    struct Rows {
        int layer = 0, rows = 0;
        bool rounded = false;
        bool alone = false;                      ///< the cards compute every pair: a helper's go on from host_out into out
        const float *x = nullptr, *host_x = nullptr;
        float *out = nullptr, *host_out = nullptr;
    };

    ~ExpertSide();
    /// Device bytes open() takes, and those lend() needs.
    static uint64_t bytes(const Setup& s);
    static uint64_t lent_bytes(const Setup& s);
    bool open(const Setup& s, std::string& err);
    /// The buffers of chunks over own_rows rows, in lent_bytes() of memory that others write between two such chunks.
    bool lend(uint8_t* at, std::string& err);
    /// Where one chunk's loan lies in the lent memory, in bytes from its start: the owner's buffers for the longest chunk
    /// (`owner_most` bytes: the main card's; a helper has none), then the ring's parts beside the side's own, then the side's
    /// buffers. Every loan ends where the longest chunk's does, and what lies before `begin` stays the experts'.
    struct Loan {
        uint64_t begin = 0;                      ///< the first byte the loan uses: the owner's `owner_bytes` lie here
        uint64_t ring = 0;                       ///< the first of its `parts` parts of the ring, which are the last in memory
        uint64_t buffers = 0;                    ///< the side's buffers, the longest chunk's for every loan
        int parts = 0;
    };
    /// A chunk's loan. `parts`: the ring's parts beside the side's own (-1: all the longest chunk has). Fewer for a shorter chunk empties fewer places, and did not pay
    /// on an RTX 2070: with none at 1,024 rows and one at 2,560 the turns took as long, and the replies found 1.4 to 2.5 points fewer
    /// experts on the card.
    static Loan loan(const Setup& s, uint64_t owner_most, uint64_t owner_bytes, int parts = -1);
    Loan loan(uint64_t owner_most, uint64_t owner_bytes, int parts = -1) const { return loan(s_, owner_most, owner_bytes, parts); }
    /// From here on the lent buffers with `parts` of the ring's parts beside its own, or its own again (-1): once everything
    /// queued on the card has run.
    bool use_lent(int parts, std::string& err);
    bool helper() const { return s_.helper; }
    int device() const { return s_.device; }
    int ring() const { return s_.parts; }        ///< the upload ring's parts beside a long chunk
    size_t ring_part() const { return part(s_); }
    uint64_t lent_bytes() const { return lent_bytes(s_); }
    /// Fewer parts of the lent ring, before lend().
    void shorten(int parts) { s_.parts = std::clamp(parts, own_parts(s_), s_.parts); }
    cudaStream_t stream() const { return s_.stream; }

    /// A new layer: the work launched before has run.
    void begin();
    /// The groups' products, `blobs` naming each one's expert on this card; `ram_form`: they lie in their form in RAM.
    bool launch(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, bool ram_form, std::string& err);
    /// The pairs of a layer whose experts the CPU may compute in host memory beside this card's work (ExpertProduct).
    int beside_pairs(int layer) const { return now_->product->beside_pairs(layer); }
    /// Starts them, before the layer's launches; `blobs`: each group's expert in host memory.
    bool beside_begin(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err);
    /// Computes them behind the layer's launches; adds the CPU's time and its waits for the card.
    bool beside_end(double& cpu_us, double& steps_us, std::string& err);
    /// Holds `reader` until the results a helper launched since begin() are in host memory, or in Rows::out.
    bool returned(cudaStream_t reader, std::string& err);

    core::ExpertCard card;
    int32_t first = 0;                           ///< its first place among every card's
    int32_t lent_from = INT32_MAX;               ///< the first of the places whose experts may have to leave: long chunks borrow
    int32_t lent_to = INT32_MAX;                 ///< those before this one, the K/V takes the others as it grows
    int32_t lent_now = INT32_MAX;                ///< the first of them a chunk or a picture has now
    int32_t picture_from = INT32_MAX;            ///< the main card's places from this one to lent_to are what a picture encoder borrows
    double link = 1.0;                           ///< its share of the uploads, by its link's speed
    CardClock clock;                             ///< of a long feed's products here

private:
    /// Pairs a launch takes in chunks of up to `rows` rows: any expert's of a chunk, and many experts' of a short one.
    static int most_pairs(const Setup& s, int rows) { return std::min(std::max(4096, s.max_rows), rows * s.model->shape().n_used); }
    static constexpr int kOwnParts = 3;          ///< of the ring: one is read, one lies ready, one fills
    static int own_parts(const Setup& s) { return s.own_rows < s.max_rows ? kOwnParts : s.parts; }
    static int more_parts(const Setup& s) { return std::max(0, s.parts - own_parts(s)); }
    /// The largest expert's room in the upload ring.
    static size_t room(const Setup& s) { return core::ExpertCard::stride({s.model->shape().largest(true), 0}); }
    /// A part of it: full of experts as most layers have them. A part holds fewer of a larger kind.
    static size_t part(const Setup& s);
    /// Scratch memory of the experts' forms in RAM: the ring's, and as much for the uploads beside it.
    static size_t scratch(const Setup& s) {
        size_t n = 0;
        for (size_t l = 0; l < s.model->shape().layers.size(); ++l)
            if (const core::ExpertForm* f = s.model->ram_form(static_cast<int>(l))) n = std::max(n, f->scratch_bytes());
        return n;
    }

    static constexpr int kOuts = 2;              ///< a helper's results: one leaves while the products fill the other
    struct Buffers {
        std::unique_ptr<ExpertProduct> product;
        int most = 0;                            ///< pairs of a launch
        float* x = nullptr;                      ///< a helper's rows
        float* out[kOuts] = {};
    };
    static uint64_t helper_floats(const Setup& s, int rows) { return (static_cast<uint64_t>(rows) + kOuts * static_cast<uint64_t>(most_pairs(s, rows))) * static_cast<uint64_t>(s.model->shape().n_in); }
    static uint64_t buffer_bytes(const Setup& s, int rows);
    bool make(Buffers& b, int rows, uint8_t* at, std::string& err);

    Setup s_;
    int n_in_ = 0;
    Buffers own_, lent_;
    Buffers* now_ = &own_;
    float* helper_mem_ = nullptr;                ///< own_'s x and out
    // a helper's
    struct Out {
        cudaEvent_t full = nullptr, left = nullptr;
    };
    /// Sends the launch's results through host_out, packed, into out: a copy, then a kernel of the main card, each beside
    /// its card's products.
    bool send_back(const Rows& r, unsigned out, int pairs, std::string& err);
    Out outs_[kOuts];
    unsigned next_out_ = 0;
    int32_t* pair_of_ = nullptr;                 ///< page-locked, by launched pair in order
    int n_back_ = 0;
    bool has_x_ = false, landing_ = false;       ///< since begin(): the rows are here; results go on into out
    cudaEvent_t back_ev_ = nullptr, landed_ev_ = nullptr;
    cudaStream_t back_stream_ = nullptr, landing_stream_ = nullptr;   ///< the second on the main card
};

}  // namespace basalt::oldgpu
