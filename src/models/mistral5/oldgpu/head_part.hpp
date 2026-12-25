// src/models/mistral5/oldgpu/head_part.hpp - the last rows of the output matrix on another card. When the logits are due,
// the other card of a split and a helper card have nothing to do, so each card computes a part of them.
#pragma once

#include "models/mistral5/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/top_logits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::models::mistral5::oldgpu {

class HeadPart {
public:
    HeadPart() = default;
    ~HeadPart();
    HeadPart(const HeadPart&) = delete;
    HeadPart& operator=(const HeadPart&) = delete;

    /// The rows the stage's own card keeps.
    static int64_t first(const Geometry& g) { return g.n_vocab / 2 / 256 * 256; }
    /// Device bytes open() takes.
    static uint64_t bytes(const Pack& p);
    bool open(const Pack& p, const uint8_t* file, int device, std::string& err);
    /// Queues this part of the logits of the normed row `x`, once `ready` has passed on the card that writes x.
    bool start(const float* x, cudaEvent_t ready, std::string& err);
    /// Queues their copy into `logits`, a whole row's, or the list of the `n` highest, with a `temperature` above 0
    /// its sum too. This, x and logits are portable page-locked memory.
    bool give(float* logits, std::string& err);
    bool list(int n, float temperature, std::string& err);
    bool wait(std::string& err);
    /// Joins the list to the first rows' in `out`; false when it was cut short.
    bool add_listed(int n, model::ShortList& out) const { return basalt::oldgpu::add_listed(list_.host, n, static_cast<int32_t>(first_), out); }
    int rows() const { return m_.n_out; }

private:
    int device_ = 0;
    int64_t first_ = 0;
    cudaStream_t stream_ = nullptr;
    void* w_ = nullptr;
    float *x_ = nullptr, *out_ = nullptr;
    basalt::oldgpu::RowList list_;
    basalt::oldgpu::Matrix m_;
    basalt::oldgpu::Dense dense_;
};

}  // namespace basalt::models::mistral5::oldgpu
