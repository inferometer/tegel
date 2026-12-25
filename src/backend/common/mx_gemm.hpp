// src/backend/common/mx_gemm.hpp - matrix products over MXFP8, Q8_0, BF16 and MXFP4 rows for cards without FP8 tensor cores.
//
// Every product is out[r] = x[r] * W^T, W [n_out][n_in] in packed rows, all device memory, and a pure enqueue on the
// stream. A row's result does not depend on how many rows share the call or on its place among them. The functions
// return false with `err` on a refused launch.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::backend::mx {

/// An MXFP8 block: 4 power-of-two scales (UE8M0), one per 32 values, then 128 E4M3 codes.
constexpr int kMxfp8Values = 128, kMxfp8Bytes = 132;
/// An MXFP4 block: a power-of-two scale (UE8M0), then 32 E2M1 codes, the first 16 in the low nibbles.
constexpr int kMxfp4Values = 32, kMxfp4Bytes = 17;
/// A Q8_0 block, as ggml stores it: an FP16 scale, then 32 int8 codes.
constexpr int kQ8Values = 32, kQ8Bytes = 34;
constexpr int64_t q8_row_bytes(int64_t n_in) { return n_in / kQ8Values * kQ8Bytes; }
constexpr int64_t mxfp8_row_bytes(int64_t n_in) { return n_in / kMxfp8Values * kMxfp8Bytes; }
constexpr int64_t mxfp4_row_bytes(int64_t n_in) { return n_in / kMxfp4Values * kMxfp4Bytes; }

struct Mxfp8 {
    const uint8_t* w = nullptr;
    int n_out = 0, n_in = 0;   ///< n_in a multiple of 128
    int top = 0;               ///< the largest scale's biased exponent (mxfp8_top)
};
/// Finds `m.top` from the rows in host memory. False when the scales span more than the tensor-core path holds exactly.
bool mxfp8_top(const uint8_t* host, Mxfp8& m);

/// FP32 products, a few rows: x [rows][n_in], out [rows][n_out]. `ld_out` in this and the products below: the values from
/// one row of out to the next, 0 for n_out.
bool mxfp8_rows(cudaStream_t s, const Mxfp8& m, const float* x, float* out, int rows, std::string& err, int ld_out = 0);
/// Many rows on the FP16 tensor cores (FP32 products on a card without them): the weights exact, x rounded to FP16 in
/// `scratch` (rows * n_in uint16).
bool mxfp8_batch(cudaStream_t s, const Mxfp8& m, const float* x, float* out, int rows, uint16_t* scratch, std::string& err, int ld_out = 0);

/// Whether the current device has the FP16 tensor cores of the batches here (sm_75 and up).
bool half_cores();
/// y[i] = x[from[i]] in FP16, `rows` rows of `width` values; `from` null: x[i].
bool to_half(cudaStream_t s, const float* x, const int32_t* from, uint16_t* y, int rows, int width, std::string& err);
/// Rows `first` to `first + rows` of x times one matrix.
struct Part {
    static constexpr int kMostRows = 128;
    const uint8_t* w;
    int32_t first, rows;
};
/// y = silu(gate) * up in FP16, for `rows` rows of [gate | up], `width` values each.
bool swiglu_to_half(cudaStream_t s, const float* gate_up, uint16_t* y, int rows, int width, std::string& err);
/// Rows bounds[e] to bounds[e + 1] times w[e], for `n` matrices, as mxfp8_parts takes them: in 128s, the rest of a matrix's rows
/// in one part of the least size that holds it. Returns how many there are of each size; at most rows / 128 + n in all.
inline std::array<int, 3> order_parts(const void* const* w, const int32_t* bounds, int n, Part* parts) {
    std::array<int, 3> of{};
    int at = 0;
    for (int size = 0; size < 3; ++size)
        for (int e = 0; e < n; ++e)
            for (int r = bounds[e]; r < bounds[e + 1]; r += Part::kMostRows) {
                const int left = std::min(bounds[e + 1] - r, Part::kMostRows);
                if ((left > 64 ? 0 : left > 32 ? 1 : 2) == size) parts[at++] = {static_cast<const uint8_t*>(w[e]), r, left}, ++of[static_cast<size_t>(size)];
            }
    return of;
}
/// Products of many MXFP8 matrices of one shape on the FP16 tensor cores: out[dst[i]] = the part's w . x[i] for its rows i.
/// x [..][n_in] in FP16; the weights exact, whatever their scales. The parts are ordered: `n128` of up to 128 rows, then
/// `n64` of up to 64, then `n32` of up to 32. They and `dst` may lie in page-locked host memory.
bool mxfp8_parts(cudaStream_t s, const Part* parts, int n128, int n64, int n32, int n_out, int n_in, const uint16_t* x, const int32_t* dst, float* out, int ld_out, std::string& err);

struct Q8 {
    const uint8_t* w = nullptr;
    int n_out = 0, n_in = 0;   ///< n_in a multiple of 128
};
/// FP32 products, a few rows, the weights exact.
bool q8_rows(cudaStream_t s, const Q8& m, const float* x, float* out, int rows, std::string& err, int ld_out = 0);

struct Bf16 {
    const uint16_t* w = nullptr;
    int n_out = 0, n_in = 0;   ///< n_in a multiple of 32
    int top = 0;               ///< the largest weight's biased exponent (bf16_top)
};
/// Finds `m.top` from the rows in host memory.
void bf16_top(const uint16_t* host, Bf16& m);

/// FP32 products, a few rows.
bool bf16_rows(cudaStream_t s, const Bf16& m, const float* x, float* out, int rows, std::string& err, int ld_out = 0);
/// Many rows on the FP16 tensor cores, as mxfp8_batch: weights under 2^-29 of the largest round, x rounds to FP16.
bool bf16_batch(cudaStream_t s, const Bf16& m, const float* x, float* out, int rows, uint16_t* scratch, std::string& err, int ld_out = 0);

/// One row of a routed expert's product.
struct Item {
    const uint8_t* blob;
    int32_t row;   ///< the row it reads
    int32_t dst;   ///< the row it writes
};
/// Items in runs that share a blob: runs8 runs of 8, then runs4 of 4, runs2 of 2, and single items.
struct Runs {
    int n8 = 0, n4 = 0, n2 = 0, n1 = 0;
    int items() const { return 8 * n8 + 4 * n4 + 2 * n2 + n1; }
};
/// The routed experts, up then down, in the arithmetic of expert_math.hpp (the host's experts give the same bits):
///   h[i] = relu2_capped(up_i x[items[i].row]);  out[items[i].dst] = down_i h[i].
/// A blob is up [n_ff][n_in] then down [n_in][n_ff], MXFP4 rows. h holds items * n_ff floats.
bool mxfp4_experts(cudaStream_t s, const Item* items, const Runs& runs, int n_in, int n_ff, float cap, const float* x,
                   float* h, float* out, std::string& err);
/// Its first half, h.
bool mxfp4_hidden(cudaStream_t s, const Item* items, const Runs& runs, int n_in, int n_ff, float cap, const float* x, float* h, std::string& err);

}  // namespace basalt::backend::mx
