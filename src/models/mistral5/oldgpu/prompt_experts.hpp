// src/models/mistral5/oldgpu/prompt_experts.hpp - a long prompt chunk's routed experts on the int8 tensor cores: the
// weights as they are, each product's input rounded to 8 bits. The CPU's experts do not round, so a chunk either runs all
// of its experts here or none.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

class PromptExperts {
public:
    /// One expert and the pairs it computes: pair p reads row p / n_used and writes row p.
    struct Work {
        const uint8_t* blob = nullptr;
        const std::vector<int32_t>* pairs = nullptr;
    };
    ~PromptExperts();

    /// Whether the current card runs the products.
    static bool covers(const Geometry& g);
    /// Device bytes open() takes.
    static uint64_t bytes(const Geometry& g, int most);
    /// `most`: the pairs of one launch. `total`: the pairs between two begin() calls, over at most n_expert experts.
    bool open(const Geometry& g, int most, int total, std::string& err);
    /// The work queued before has run.
    void begin() { used_ = 0; }
    /// out[p] = expert(x[p / n_used]) for the work's pairs p, at most `most` of them; `packed`: the i-th pair in out[i].
    /// `hidden`: most * n_ff_exp floats.
    bool run(cudaStream_t s, const std::vector<Work>& work, const float* x, float* hidden, float* out, bool packed, std::string& err);

private:
    int n_in_ = 0, n_ff_ = 0, k_ = 0;
    float cap_ = 0.0f;
    std::unique_ptr<prefill::mmq::Context> products_;
    void* rounded_ = nullptr;
    int32_t* same_ = nullptr;                          ///< i at i
    uint8_t* tables_ = nullptr;   ///< page-locked; the card reads them in place: a copy would wait behind the experts on their way up
    size_t used_ = 0;
};

}  // namespace basalt::models::mistral5::oldgpu
