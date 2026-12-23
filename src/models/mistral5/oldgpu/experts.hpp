// src/models/mistral5/oldgpu/experts.hpp - a card's share of the routed experts: the most used ones resident, a
// prompt's others streamed through staging buffers, the rest computed by the CPU. Card and CPU give the same bits, and
// a long chunk runs on the card alone, so where an expert runs never shows in the output. The experts off the card are
// held in page-locked RAM, as many as fit; one that leaves the card takes the RAM of the one that replaced it.
#pragma once

#include "backend/common/mx_gemm.hpp"
#include "basalt/core/copy_crew.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_heat.hpp"
#include "basalt/core/expert_uploads.hpp"
#include "basalt/core/ram_load.hpp"
#include "models/mistral5/oldgpu/prompt_experts.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

class RoutedExperts {
public:
    struct Setup {
        const Geometry* geo = nullptr;
        const uint8_t* blobs = nullptr;                      ///< the pack's experts section, mapped
        core::FileRange file;                                ///< the same section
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

    /// Reads the experts off the card into page-locked RAM, as many as leave the RAM reserve free.
    bool hold(std::string& err);

    /// Before a forward's layers, with no work on the stage's stream: the experts decoded tokens missed that are now
    /// used more than residents start on their way into the tier. A prompt waits for them.
    bool begin(bool prompt, std::string& err);
    /// After its layers.
    void end(int rows) { heat_.advance(rows); }

    /// A long prompt chunk uses most of a layer's experts: the likeliest of those off the card start on their way up while
    /// the layer's other work runs. The next run() is this layer's.
    bool read_ahead(int layer, int rows, std::string& err);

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
    uint64_t held_bytes() const { return static_cast<uint64_t>(places_) * blob_bytes_; }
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
    bool stream_missing(const Call& c, std::vector<Group>& g, std::string& err);
    /// The pairs of `ids` (-1: not among them), whose blobs lie `blob_bytes_` apart from `base` on.
    bool on_cpu(const Call& c, const uint8_t* base, int n, const std::vector<int32_t>& ids, std::string& err);
    size_t key(int layer, int expert) const { return static_cast<size_t>(layer) * static_cast<size_t>(s_.geo->n_expert) + static_cast<size_t>(expert); }
    uint8_t* place(int32_t p) const { return ram_.data() + static_cast<size_t>(p) * blob_bytes_; }
    const uint8_t* in_file(int layer, int expert) const { return s_.blobs + s_.layers[layer].offset + static_cast<uint64_t>(expert) * blob_bytes_; }
    const uint8_t* blob(int layer, int expert) const {
        const int32_t p = place_[key(layer, expert)];
        return p >= 0 ? place(p) : in_file(layer, expert);
    }
    void drop_ram();
    /// Queues the copy of the expert in `slot` to RAM place `p` before its successor overwrites it.
    bool bring_back(int32_t slot, size_t expert, int32_t p, std::string& err);

    static constexpr int kStageBlobs = 16;       ///< experts a staging buffer holds
    static constexpr int kStages = 8;            ///< what read_ahead sends at most
    static constexpr int kHostStages = 3;
    static constexpr int kAheadRows = 512;
    static constexpr int kMaxItems = 4096;       ///< pairs a launch takes: the hidden rows' buffer
    static constexpr int kStreamPairs = 6;       ///< a prompt's expert with fewer pairs costs less on the CPU than its copy
    static constexpr int kUploads = 4;           ///< admissions under way at once
    static constexpr int kCopyHelpers = 3;
    static constexpr int kCpuRows = 256;
    static constexpr int kSharedRows = 64;       ///< a longer chunk's experts all run on the card, on its int8 cores if it has them

    struct Stage {
        uint8_t* dev = nullptr;
        cudaEvent_t copied = nullptr, used = nullptr;
        std::vector<int32_t> experts;            ///< by place
    };
    struct HostStage {                           ///< for the experts the bus cannot read where they are
        uint8_t* mem = nullptr;
        cudaEvent_t copied = nullptr;
    };
    /// Queues the copies of a layer's experts into `b`, after the last launch that reads it.
    bool send(Stage& b, int layer, std::vector<int32_t> experts, std::string& err);
    Setup s_;
    int n_in_ = 0, n_ff_ = 0, k_ = 0;
    size_t blob_bytes_ = 0;
    core::ExpertCache cache_;
    core::ExpertHeat heat_;
    core::ExpertUploads uploads_;
    core::CopyCrew crew_;
    cudaStream_t copy_ = nullptr;
    Stage stage_[kStages];
    HostStage host_stage_[kHostStages];
    unsigned next_stage_ = 0, next_host_ = 0;
    int ahead_ = 0;                              ///< stages from next_stage_ on that read_ahead filled
    backend::mx::Item *items_h_ = nullptr, *items_d_ = nullptr;
    int n_items_ = 0;
    float* hidden_ = nullptr;
    std::unique_ptr<PromptExperts> int8_;
    std::vector<int32_t> ram_ids_, file_ids_;
    std::vector<float> ones_, unused_;
    std::vector<std::pair<int, int>> missed_;    ///< by decoded tokens since begin()
    int64_t lookups_ = 0, hits_ = 0;

    core::RamAllocation ram_;
    core::RamPin ram_pin_;
    int64_t places_ = 0, in_file_ = 0;
    std::vector<int32_t> place_;                 ///< by expert: its RAM place, or -1
    std::vector<int32_t> spare_;                 ///< RAM places no expert has
    std::vector<uint8_t> arriving_;              ///< by RAM place: a copy into it is queued on the stream
    std::vector<size_t> owner_;                  ///< by slot
    std::vector<std::pair<int32_t, size_t>> landing_;   ///< (slot, expert) uploads whose RAM place is still read
};

}  // namespace basalt::models::mistral5::oldgpu
