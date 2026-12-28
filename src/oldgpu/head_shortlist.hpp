// src/oldgpu/head_shortlist.hpp - the scores of the likeliest tokens alone (--head-shortlist). The output matrix is the
// largest that a written token reads whole. In Q6_K a weight's high 2 bits lie apart from its low 4, so a first pass over them and the
// scales estimates every score; then only the tokens whose estimate comes near the best ones get their score, with the bits the
// whole product gives it. A token the estimate puts too low is missed: the result may differ from the whole product's.
//
// The idea is Basalt's two-stage head for newer cards (src/kernels/cuda/q6k_vhead.cu, Jesus Gulfo, 3545989dc), which estimates from
// a 2-bit copy of the matrix and scores what lies within 4 of the 64th best. This is written new, for the matrix as the pack
// has it, without a copy.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::oldgpu {

class HeadShortlist {
public:
    static constexpr int kMostRows = 4;      ///< of activations at once
    static constexpr int kBest = 64;         ///< the margin counts from the estimate of this rank
    static constexpr int kListed = 32;       ///< so many of a row's highest scores are asked for at most

    HeadShortlist() = default;
    ~HeadShortlist() { close(); }
    HeadShortlist(const HeadShortlist&) = delete;
    HeadShortlist& operator=(const HeadShortlist&) = delete;

    /// Whether it takes a matrix [n_out][n_in] of the type (backend::QuantFormat).
    static bool takes(int type, int64_t n_out, int64_t n_in);
    static uint64_t bytes(int64_t n_in);     ///< on the card
    cudaError_t open(int64_t n_in);
    void close();
    bool is_open() const { return room_ != nullptr; }
    /// out [rows][n_out]: the scores of x [rows][n_in] whose estimate lies no more than `margin` below the kBest-th highest of
    /// their row, and of those that another row asks for; the lowest float for all others. `as_bf16`: the weights rounded to
    /// BF16. x and w lie on 16-byte boundaries.
    cudaError_t run(cudaStream_t s, const uint8_t* w, bool as_bf16, int n_out, int n_in, const float* x, int rows, float margin, float* out);

private:
    uint8_t* room_ = nullptr;
};

}  // namespace basalt::oldgpu
