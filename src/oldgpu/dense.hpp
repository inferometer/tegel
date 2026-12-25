// src/oldgpu/dense.hpp - the dense matrices of a pack, each in the type the pack stores it in, and their products.
//
// Two arithmetics. `cores` false: FP32 on every card, for a decoded window or a short chunk; a row's bits are its own, in any
// call (row_product.hpp). `cores` true: a long prompt chunk on the card's tensor cores or byte dot
// products, the activations rounded to 8 bits (16 against Q8_0, FP16 against BF16 and MXFP8).
//
// A stage keeps one Dense per card: need() every matrix, open(), then load() and run() each.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::oldgpu {

constexpr int kQ8 = 8, kBf16 = 30, kMxfp8 = 46;   ///< types with products of their own (types: backend::QuantFormat)

struct Matrix {
    int type = -1;
    const uint8_t* w = nullptr;   ///< the packed rows on the card, 16-byte aligned
    int n_out = 0, n_in = 0;
    int top = 0;         ///< the largest exponent, for the FP16 products of BF16 and MXFP8
    bool int8 = false;   ///< the int8 products take it (Dense::load)
    size_t tail = 0;     ///< zeros behind the last row
    bool on_cpu = false; ///< the CPU may compute its few rows: Q8_0 and FP8 rows then keep the CPU's order of sums on the card too
};
/// The bytes of [n_out][n_in] in `type`; 0 for a type or a width without products here.
uint64_t matrix_bytes(int type, int64_t n_out, int64_t n_in);
/// The tail the int8 products read past a matrix whose rows have n_in values; 0 for a type they do not take.
uint64_t matrix_tail(int type, int64_t n_in);
/// Finds `m.top` from the rows in host memory. False when the FP16 products do not hold their range.
bool find_top(const uint8_t* host, Matrix& m);

/// One card's products.
class Dense {
public:
    static constexpr int kPiece = 512;   ///< rows a prompt product takes at once

    /// What the matrices ask of the buffers.
    struct Room {
        int rows = 0;         ///< the most rows of a prompt chunk's product
        int n_in = 0;         ///< the widest matrix
        bool half = false;    ///< FP16 rows
        bool codes = false;   ///< 8-bit rows
        bool wide = false;    ///< and their low halves
        bool half_cores = true;   ///< every card of the run has FP16 tensor cores; else no card uses them for BF16 and MXFP8
        void need(int type, int width);
        uint64_t bytes() const;   ///< on the card
    };

    Dense() = default;
    ~Dense();
    Dense(const Dense&) = delete;
    Dense& operator=(const Dense&) = delete;
    bool open(const Room& room, std::string& err);
    /// Readies a matrix's int8 products where the card has them.
    void load(Matrix& m) const;
    /// out [rows][n_out] = x [rows][n_in] W^T. `same_x`: the values at x are those of the last run. `ld_out`: from one row of
    /// out to the next (0: n_out).
    bool run(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x = false, int64_t ld_out = 0);

private:
    uint16_t* half_ = nullptr;
    void *codes_ = nullptr, *codes_low_ = nullptr;   ///< the rows' codes, and the low bytes of 16-bit ones
    int32_t *same_ = nullptr, *spans_ = nullptr;     ///< 0, 1, ...; {0, n} for every row count n
    bool half_cores_ = true;
    const float* coded_ = nullptr;                   ///< the rows codes_ holds
    int coded_as_ = -1;                              ///< in which layout
    std::unique_ptr<prefill::mmq::Context> int8_;
};

}  // namespace basalt::oldgpu
