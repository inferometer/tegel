// src/oldgpu/head_part.hpp - the last rows of the output matrix on another card. When the logits are due, the other card of
// a split and a helper card have nothing to do, so each card computes a part of them.
#pragma once

#include "oldgpu/dense.hpp"
#include "oldgpu/top_logits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

class HeadPart {
public:
    /// The output matrix [n_vocab][n_embd] as the pack has it, `bytes` long at `host`.
    struct Head {
        int type = -1;
        const uint8_t* host = nullptr;
        uint64_t bytes = 0;
        int64_t n_vocab = 0, n_embd = 0;
        int rows = 1;   ///< of a forward, the most whose logits are due at once
    };

    HeadPart() = default;
    ~HeadPart();
    HeadPart(const HeadPart&) = delete;
    HeadPart& operator=(const HeadPart&) = delete;

    /// The rows the stage's own card keeps.
    static int64_t first(int64_t n_vocab) { return n_vocab / 2 / 256 * 256; }
    /// Device bytes open() takes.
    static uint64_t bytes(const Head& h);
    bool open(const Head& h, int device, std::string& err);
    /// Queues this part of the logits of the `rows` normed rows at `x`, once `ready` has passed on the card that writes x.
    bool start(const float* x, int rows, cudaEvent_t ready, std::string& err);
    /// Queues the copy of row `row`'s into `logits`, a whole row's, or the list of its `n` highest, with a `temperature`
    /// above 0 its sum too. This, x and logits are portable page-locked memory.
    bool give(int row, float* logits, std::string& err);
    bool list(int row, int n, float temperature, std::string& err);
    bool wait(std::string& err);
    /// Joins the list to the first rows' in `out`; false when it was cut short.
    bool add_listed(int n, model::ShortList& out) const { return oldgpu::add_listed(list_.host, n, static_cast<int32_t>(first_), out); }
    int rows() const { return m_.n_out; }

private:
    int device_ = 0;
    int64_t first_ = 0;
    cudaStream_t stream_ = nullptr;
    void* w_ = nullptr;
    float *x_ = nullptr, *out_ = nullptr;
    RowList list_;
    Matrix m_;
    Dense dense_;
};

}  // namespace basalt::oldgpu
