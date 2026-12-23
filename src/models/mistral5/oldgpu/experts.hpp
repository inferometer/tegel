// src/models/mistral5/oldgpu/experts.hpp - a card's share of the routed experts: the most used ones resident, a
// prompt's others streamed through staging buffers, the rest computed by the CPU. Card and CPU give the same bits, so
// where an expert runs never shows in the output.
#pragma once

#include "backend/common/mx_gemm.hpp"
#include "basalt/core/copy_crew.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_heat.hpp"
#include "basalt/core/expert_uploads.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

class RoutedExperts {
public:
    struct Setup {
        const Geometry* geo = nullptr;
        const uint8_t* blobs = nullptr;                      ///< the pack's experts section in host memory
        const ExpertLayer* layers = nullptr;                 ///< this card's MoE layers
        int n_layers = 0;
        int max_rows = 0;
        int device = 0;
        std::vector<std::pair<int32_t, int32_t>> ranked;     ///< (layer here, expert), most used first, every pair
        cudaStream_t stream = nullptr;                       ///< the stage's
    };
    ~RoutedExperts();

    /// The staging buffers; the resident experts come after everything else has its memory (fill).
    bool open(const Setup& s, std::string& err);
    /// Loads the first experts of the ranking into what the card has free beyond `keep_free` bytes.
    bool fill(uint64_t keep_free, std::string& err);

    /// Before a forward's layers, with no work on the stage's stream: the experts decoded tokens missed that are now
    /// used more than residents start on their way into the tier. A prompt waits for them.
    bool begin(bool prompt, std::string& err);
    /// After its layers.
    void end(int rows) { heat_.advance(rows); }

    /// One layer's rows. `ids`, `host_x` and `off` are host memory the card's queued work no longer touches.
    struct Call {
        int layer = 0, rows = 0;
        bool prompt = false;
        const int32_t* ids = nullptr;      ///< [rows][n_used]
        const float* x = nullptr;          ///< [rows][n_latent] on the card
        const float* host_x = nullptr;     ///< the same rows
        float* out = nullptr;              ///< [rows * n_used][n_latent] on the card
        float* host_out = nullptr;         ///< the same shape, for the pairs `off` the card
        uint8_t* off = nullptr;            ///< [rows * n_used]
    };
    /// On return the card's pairs are queued on the stream and the CPU's are in host_out.
    bool run(const Call& c, std::string& err);

    int64_t slots() const { return cache_.slots(); }
    int64_t total() const { return s_.n_layers == 0 ? 0 : static_cast<int64_t>(s_.n_layers) * s_.geo->n_expert; }
    int64_t bytes() const { return cache_.bytes(); }
    int64_t lookups() const { return lookups_; }
    int64_t hits() const { return hits_; }

private:
    struct Group {   ///< an expert's pairs
        int expert = 0;
        std::vector<int32_t> pairs;
    };
    /// Appends the items of groups [from, to) in runs, `blob_of` naming each group's blob on the card.
    template <class BlobOf>
    backend::mx::Runs append(const std::vector<Group>& g, size_t from, size_t to, BlobOf blob_of);
    bool launch(const Call& c, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err);
    bool stream_missing(const Call& c, const std::vector<Group>& g, std::string& err);
    bool on_cpu(const Call& c, std::string& err);
    const uint8_t* blob(int layer, int expert) const {
        return s_.blobs + s_.layers[layer].offset + static_cast<uint64_t>(expert) * s_.layers[layer].blob_bytes;
    }

    static constexpr int kStageBlobs = 16;       ///< experts a staging buffer holds
    static constexpr int kStages = 3;
    static constexpr int kMaxItems = 4096;       ///< pairs a launch takes: the hidden rows' buffer
    static constexpr int kStreamPairs = 6;       ///< a prompt's expert with fewer pairs costs less on the CPU than its copy
    static constexpr int kUploads = 4;           ///< admissions under way at once
    static constexpr int kCopyHelpers = 3;
    static constexpr int kCpuRows = 256;

    struct Stage {
        uint8_t *host = nullptr, *dev = nullptr;
        cudaEvent_t copied = nullptr, used = nullptr;
    };
    Setup s_;
    int n_in_ = 0, n_ff_ = 0, k_ = 0;
    size_t blob_bytes_ = 0;
    core::ExpertCache cache_;
    core::ExpertHeat heat_;
    core::ExpertUploads uploads_;
    core::CopyCrew crew_;
    cudaStream_t copy_ = nullptr;
    Stage stage_[kStages];
    int next_stage_ = 0;
    backend::mx::Item *items_h_ = nullptr, *items_d_ = nullptr;
    int n_items_ = 0;
    float* hidden_ = nullptr;
    std::vector<int32_t> cpu_ids_;
    std::vector<float> ones_, unused_;
    std::vector<std::pair<int, int>> missed_;    ///< by decoded tokens since begin()
    int64_t lookups_ = 0, hits_ = 0;
};

}  // namespace basalt::models::mistral5::oldgpu
