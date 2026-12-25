// src/oldgpu/expert_side.hpp - a card that computes routed experts: its places and upload ring, and the
// products. The main card's results stay where the sum reads them; a helper's rows come from host memory and its results
// go back there.
#pragma once

#include "basalt/core/expert_card.hpp"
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
        int device = 0;
        int reader = 0;                          ///< the main card
        cudaStream_t stream = nullptr;           ///< the main card's; a helper makes its own
        bool helper = false;
        bool rounds = false;                     ///< long chunks take the rounded products
        int parts = 0;                           ///< of the upload ring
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
    /// Device bytes open() takes.
    static uint64_t bytes(const Setup& s);
    bool open(const Setup& s, std::string& err);
    bool helper() const { return s_.helper; }
    int device() const { return s_.device; }
    cudaStream_t stream() const { return s_.stream; }

    /// A new layer: the work launched before has run.
    void begin();
    /// The groups' products, `blobs` naming each one's expert on this card.
    bool launch(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err);
    /// The pairs of a layer whose experts the CPU may compute in host memory beside this card's work (ExpertProduct).
    int beside_pairs(int layer) const { return product_->beside_pairs(layer); }
    /// Starts them, before the layer's launches; `blobs`: each group's expert in host memory.
    bool beside_begin(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err);
    /// Computes them behind the layer's launches; adds the CPU's time and its waits for the card.
    bool beside_end(double& cpu_us, double& steps_us, std::string& err);
    /// Holds `reader` until the results a helper launched since begin() are in host memory, or in Rows::out.
    bool returned(cudaStream_t reader, std::string& err);

    core::ExpertCard card;
    int32_t first = 0;                           ///< its first place among every card's
    double link = 1.0;                           ///< its share of the uploads, by its link's speed

private:
    /// Pairs a launch takes: any expert's of a chunk, and many experts' of a short one.
    static int most_pairs(const Setup& s) { return std::min(std::max(4096, s.max_rows), s.max_rows * s.model->shape().n_used); }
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

    Setup s_;
    int n_in_ = 0;
    std::unique_ptr<ExpertProduct> product_;
    // a helper's
    struct Out {
        float* rows = nullptr;
        cudaEvent_t full = nullptr, left = nullptr;
    };
    static constexpr int kOuts = 2;              ///< one leaves while the products fill the other
    /// Sends the launch's results through host_out, packed, into out: a copy, then a kernel of the main card, each beside
    /// its card's products.
    bool send_back(const Rows& r, Out& o, int pairs, std::string& err);
    float* x_ = nullptr;
    Out outs_[kOuts];
    unsigned next_out_ = 0;
    int32_t* pair_of_ = nullptr;                 ///< page-locked, by launched pair in order
    int n_back_ = 0;
    bool has_x_ = false, landing_ = false;       ///< since begin(): the rows are here; results go on into out
    cudaEvent_t back_ev_ = nullptr, landed_ev_ = nullptr;
    cudaStream_t back_stream_ = nullptr, landing_stream_ = nullptr;   ///< the second on the main card
};

}  // namespace basalt::oldgpu
