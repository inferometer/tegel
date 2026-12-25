// src/oldgpu/dense.hpp - the dense matrices of a pack, in the form it stores them, and their products.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::oldgpu {

constexpr int kQ8 = 8, kBf16 = 30, kMxfp8 = 46;   ///< a tensor's type in the pack

struct Matrix {
    int type = -1;
    const uint8_t* w = nullptr;
    int n_out = 0, n_in = 0;
    int top = 0;         ///< the largest exponent, for the FP16 products of BF16 and MXFP8
    bool int8 = false;   ///< the int8 products take it (Dense::load)
    size_t tail = 0;     ///< zeros behind the last row
};
/// The bytes of [n_out][n_in] in `type`; 0 for a type without products here.
uint64_t matrix_bytes(int type, int64_t n_out, int64_t n_in);
/// The tail the int8 products read past a matrix whose rows have n_in values; 0 for a type they do not take.
uint64_t matrix_tail(int type, int64_t n_in);
/// Finds `m.top` from the rows in host memory. False when the FP16 products do not hold their range.
bool find_top(const uint8_t* host, Matrix& m);

/// One stage's products on the current card.
class Dense {
public:
    static constexpr int kPiece = 512;   ///< rows a tensor-core product takes at once
    Dense() = default;
    ~Dense();
    Dense(const Dense&) = delete;
    Dense& operator=(const Dense&) = delete;
    /// Device bytes open() takes.
    static uint64_t bytes(int rows, int n_in, bool q8);
    /// Room for `rows` rows of `n_in` values; `q8`: Q8_0 matrices come too.
    bool open(int rows, int n_in, bool q8, std::string& err);
    /// Readies a matrix's int8 products where the card has them.
    void load(Matrix& m) const;
    /// out [rows][n_out] = x [rows][n_in] W^T. `cores`: on tensor cores where the card has them. Without, a row has the
    /// same bits in any call. `same_x`: the values at x are those of the last run.
    bool run(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x = false);

private:
    uint16_t* half_ = nullptr;
    void *codes_ = nullptr, *codes_low_ = nullptr;   ///< the rows' 16-bit codes, high and low bytes
    int32_t *same_ = nullptr, *spans_ = nullptr;     ///< 0, 1, ...; {0, n} for every row count n
    const float* coded_ = nullptr;                   ///< the rows codes_ holds
    std::unique_ptr<prefill::mmq::Context> int8_;
};

}  // namespace basalt::oldgpu
