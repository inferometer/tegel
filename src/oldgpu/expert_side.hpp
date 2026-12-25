// src/oldgpu/expert_side.hpp - a card that computes routed experts: its places and upload ring, and the
// products. The main card's results stay where the sum reads them; a helper's rows come from host memory and its results
// go back there.
#pragma once

#include "backend/common/mx_gemm.hpp"
#include "basalt/core/expert_card.hpp"
#include "models/mistral5/oldgpu/prompt_experts.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::oldgpu {
using models::mistral5::Geometry, models::mistral5::ExpertLayer, models::mistral5::oldgpu::PromptExperts;

class ExpertSide {
public:
    struct Setup {
        const Geometry* geo = nullptr;
        int max_rows = 0;
        int device = 0;
        cudaStream_t stream = nullptr;           ///< the main card's; a helper makes its own
        bool helper = false;
        bool int8 = false;                       ///< long chunks run on the int8 cores
        size_t blob_bytes = 0;
        int parts = 0;                           ///< of the upload ring
    };
    struct Group {                               ///< an expert's pairs
        int expert = 0;
        std::vector<int32_t> pairs;
    };
    /// A layer's rows and where its pairs' results go, on the main card and in page-locked memory every card reads.
    struct Rows {
        int rows = 0;
        bool rounded = false;                    ///< on the int8 cores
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
    /// Holds `reader` until the results a helper launched since begin() are in host memory.
    bool returned(cudaStream_t reader, std::string& err);

    core::ExpertCard card;
    int32_t first = 0;                           ///< its first place among every card's
    double link = 1.0;                           ///< its share of the uploads, by its link's speed

private:
    /// Pairs a launch takes, the hidden rows' buffer: any expert's of a chunk, and many experts' of a short one.
    static int most_items(const Setup& s) { return std::min(std::max(4096, s.max_rows), s.max_rows * s.geo->n_used); }

    backend::mx::Runs append(const std::vector<Group>& g, size_t from, size_t to, const std::vector<const uint8_t*>& blobs);

    Setup s_;
    int n_in_ = 0, n_ff_ = 0, k_ = 0;
    backend::mx::Item *items_h_ = nullptr, *items_d_ = nullptr;
    int n_items_ = 0;
    float* hidden_ = nullptr;
    std::unique_ptr<PromptExperts> int8_;
    // a helper's
    float *x_ = nullptr, *out_ = nullptr;
    int32_t* pair_of_ = nullptr;                 ///< page-locked, by launched pair in order
    int n_back_ = 0;
    bool has_x_ = false;
    cudaEvent_t back_ev_ = nullptr;
};

}  // namespace basalt::oldgpu
