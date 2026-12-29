// src/oldgpu/dense.hpp - the dense matrices of a pack, each in the type the pack stores it in, and their products.
//
// Two arithmetics. `cores` false: FP32 on every card, for a decoded window or a short chunk; a row's bits are its own, in any
// call (row_product.hpp). With Room::few the types IQ1_S to IQ3_S meet 8-bit activations there instead (q8_rows.hpp), or any
// type 16-bit ones (q16_rows.hpp), a row's bits again its own. `cores` true: a long prompt chunk on the card's tensor cores or byte dot products, the activations rounded to 8 bits
// (16 against Q8_0, FP16 against BF16 and MXFP8).
//
// A stage keeps one Dense per card: need() every matrix, open(), then load() and run() each.
#pragma once

#include "basalt/backend/types.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/row_inputs.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace basalt::oldgpu {

constexpr int kQ8 = 8, kBf16 = 30, kMxfp8 = 46;   ///< types with products of their own (types: backend::QuantFormat)

struct Matrix {
    int type = -1;
    const uint8_t* w = nullptr;   ///< the packed rows on the card, 16-byte aligned
    int n_out = 0, n_in = 0;
    int top = 0;         ///< the largest exponent, for the FP16 products of BF16 and MXFP8
    bool int8 = false;   ///< the int8 products take it (Dense::load)
    size_t tail = 0;     ///< zeros behind the last row
    bool by_column = false;   ///< in the form of q8_columns.hpp, for inputs that are mostly zero (lay)
    float scale = 1.0f;              ///< a factor of every output (pack_form.hpp)
    const float* scales = nullptr;   ///< another for each, on the card; null: none
    bool on_cpu = false; ///< the CPU may compute its few rows: Q8_0 and FP8 rows then keep the CPU's order of sums on the card too
};
/// The bytes of [n_out][n_in] in `type`; 0 for a type or a width without products here.
uint64_t matrix_bytes(int type, int64_t n_out, int64_t n_in);
/// The tail the int8 products read past a matrix whose rows have n_in values; 0 for a type they do not take.
uint64_t matrix_tail(int type, int64_t n_in);
/// Whether lay() can turn a matrix.
bool has_columns(const Matrix& m);
/// The room lay() needs for a matrix's other form: its bytes and the tail behind them.
uint64_t other_form_bytes(const Matrix& m);
/// Writes the matrix by columns, or by rows again, into `spare`, other_form_bytes() with zeros where the tail is; the old
/// place is then the spare one.
bool lay(cudaStream_t s, Matrix& m, bool by_column, uint8_t*& spare, std::string& err);
/// Finds `m.top` from the rows in host memory. False when the FP16 products do not hold their range.
bool find_top(const uint8_t* host, Matrix& m);

/// A bit a type, for Dense::Room::few_types.
constexpr uint64_t few_types(std::initializer_list<backend::QuantFormat> types) {
    uint64_t bits = 0;
    for (const backend::QuantFormat t : types) bits |= uint64_t{1} << static_cast<int>(t);
    return bits;
}
/// The types whose few rows meet 8-bit activations in any model: those Muse's gate admitted (docs/oldgpu/TECHNIQUES.md, 40).
/// With the others Muse's rows of long conversations missed the limits, so a model adds them only on its own gate's word.
inline constexpr uint64_t kFewLow = few_types({backend::QuantFormat::IQ1_S, backend::QuantFormat::IQ1_M, backend::QuantFormat::IQ2_XXS, backend::QuantFormat::IQ2_XS,
                                               backend::QuantFormat::IQ2_S, backend::QuantFormat::IQ3_XXS, backend::QuantFormat::IQ3_S});
/// Whether the rounded rows of the types `types` take a matrix of this type and width.
bool few_takes(uint64_t types, int type, int64_t n_in);
/// The other types q8_rows.hpp has, but for Q8_0.
inline constexpr uint64_t kFewMore = few_types({backend::QuantFormat::IQ4_XS, backend::QuantFormat::IQ4_NL, backend::QuantFormat::Q2_K, backend::QuantFormat::Q3_K,
                                                backend::QuantFormat::Q4_K, backend::QuantFormat::Q5_K, backend::QuantFormat::Q6_K});

/// Every type with such rows, for Dense::Room::few_fine.
inline constexpr uint64_t kFewAll = kFewLow | kFewMore | few_types({backend::QuantFormat::Q8_0});
/// The types of `types` in words, for a start line: "IQ1 to IQ3, IQ4, Q2_K to Q6_K and Q8_0".
std::string few_names(uint64_t types);

/// Counts a matrix of `type` (as Matrix::type: a block type, or below 0) and `bytes` for `--row-inputs auto`.
inline void add_matrix(RowFile& file, int type, uint64_t bytes) {
    if (type < 0 || type >= 64) return;
    const uint64_t bit = uint64_t{1} << type;
    if ((kFewLow & bit) != 0) file.low += bytes;
    else if ((kFewAll & bit) != 0) file.more += bytes;
}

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
        bool half_cores = false;  ///< every card of the run has FP16 tensor cores, so a chunk uses them for BF16 and MXFP8
        int columns_out = 0;  ///< the most outputs of a matrix by columns
        int few = 0;          ///< above 0: rows without `cores` go through q8_rows.hpp, so many at a time, for the types of few_types
        uint64_t few_types = kFewLow;   ///< a bit a type
        bool few_fine = false;   ///< their activations in 16 bits (q16_rows.hpp) instead of 8
        int matrices = 0;        ///< need()'s calls: the matrices, where a model calls it once for each
        int takes[64] = {};      ///< of them, by type, those of a width q8_rows.hpp takes
        void need(int type, int width);
        /// The matrices whose few rows are rounded, of `matrices`.
        int rounded() const;
        uint64_t bytes() const;   ///< on the card
    };

    Dense() = default;
    ~Dense();
    Dense(const Dense&) = delete;
    Dense& operator=(const Dense&) = delete;
    bool open(const Room& room, std::string& err);
    /// Readies a matrix's int8 products where the card has them.
    void load(Matrix& m) const;
    /// A matrix by columns gives the bits of its rows with `cores` false, and has no products with it true.
    /// out [rows][n_out] = x [rows][n_in] W^T. `same_x`: the values at x are those of the last run. `ld_out`: from one row of
    /// out to the next (0: n_out).
    bool run(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x = false, int64_t ld_out = 0);
    /// Matrices of one shape that give a sum: out [rows][n_out] = the sum over j of x_j W_j^T, x_j's row r at x + j * next +
    /// r * ld floats, both multiples of n_in. On the tensor cores one product takes matrices of one type that lie one behind
    /// the other (Memory::join) for up to kSumRows rows.
    struct Sum {
        std::vector<Matrix> parts;
        bool one = false;     ///< load(Sum&): a product takes them all
    };
    static constexpr int kSumRows = 16;
    /// Whether the current card takes matrices of this type with `n_out` rows as one int8 product. Elsewhere, and where run()
    /// is not given `cores`, a matrix is better left whole than cut into the parts of a sum.
    static bool sums(int type, int n_out);
    void load(Sum& m) const;
    /// `each`: room for [parts][min(rows, kSumRows)][n_out], or for a part's rows where they are taken one by one.
    bool run(cudaStream_t s, const Sum& m, const float* x, int64_t next, int64_t ld, float* each, float* out, int rows, bool cores, std::string& err);

private:
    /// run() without the matrix's scales, but for `by`, which a product that applies it itself sets to 1.
    bool multiply(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x, int64_t ld_out, float& by);
    bool half_cores_ = false;
    int rows_ = 0;                                   ///< that the codes hold
    uint16_t* half_ = nullptr;
    void *codes_ = nullptr, *codes_low_ = nullptr;   ///< the rows' codes, and the low bytes of 16-bit ones
    float* sums_ = nullptr;                          ///< q8_by_column's
    int32_t *same_ = nullptr, *spans_ = nullptr;     ///< 0, 1, ...; {0, n} for every row count n
    const float* coded_ = nullptr;                   ///< the rows codes_ holds
    int coded_as_ = -1;                              ///< in which layout
    int32_t *part_ids_ = nullptr, *part_bounds_ = nullptr;   ///< run(Sum)'s tables of rows
    std::unique_ptr<prefill::mmq::Context> int8_;
    /// run() by q8_rows.hpp or q16_rows.hpp.
    bool few_codes(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, std::string& err, bool same_x, int64_t ld_out);
    void* few_ = nullptr;
    int few_rows_ = 0;
    uint64_t few_types_ = 0;
    bool few_fine_ = false;
    const float* few_of_ = nullptr;                  ///< the rows few_ holds
};

}  // namespace basalt::oldgpu
