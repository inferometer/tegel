// src/oldgpu/mla.hpp - attention over one shared latent a position (MLA with the key projection absorbed into the query),
// for cards without FP8 tensor cores: Hy4-flash and Hy4.1-flash; ERNIE 5.5 and GLM 5.3 Flash have the same form.
//
// A cached position is one row of `rank` latent values (normed) and `rot` rotated values, read by every head. A head's
// query is [rank absorbed values | rot rotated values]; its score with a cell is scale * (query . row), the softmax's
// denominator also holds exp(sink[head]), and the output is the weighted sum of the rows' latent parts.
//
// The formulas are those of Basalt's include/basalt/models/hy4flash/kernels.hpp (mla_prepare, mla_attend), which follow
// llama.cpp's hy_v4_flash graph (MIT, The ggml authors). The kernels here are plain FP32 for sm_60 to sm_86: no cp.async,
// no tensor cores, and one stated order for every sum, so a row has the same bits in any call and beside any other rows.
// Against Basalt's kernels the values agree within rounding, not bit for bit (other orders of the sums, 1 / sqrt in place
// of rsqrt). The host functions at the end are plain references in double precision for the parity test
// (tests/oldgpu/mla_parity.cpp), not twins with the card's bits.
//
// Device pointers unless noted; a call enqueues on the stream; a failed launch throws std::runtime_error.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::mla {

inline constexpr int kMostRank = 512, kMostRot = 64;   ///< what the kernels' shared memory holds
inline constexpr int kHeadGroup = 16;                  ///< heads that read a cell together; `heads` is a multiple of 8

struct Shape {
    int heads = 0;
    int plain = 0;            ///< a query head's values before the rotated ones (absorbed into `rank` by the key matrix)
    int rot = 0;              ///< rotated values, pairs (2i, 2i + 1) by position * base^(-2i / rot)
    int rank = 0;             ///< the latent, a multiple of 256
    float base = 1e4f;
    float scale = 1.0f;       ///< of the scores
    float eps = 1e-5f;        ///< of the latent's norm
    /// Pictures: [cell][3] = t, h, w on the card. Pair i turns by the cell's h where i % 3 == 1 and i < 3 * sec_h, by its w
    /// where i % 3 == 2 and i < 3 * sec_w, else by its t. Null: every pair turns by the position, as text does.
    const int32_t* cell_pos = nullptr;
    int sec_h = 0, sec_w = 0;
};

/// How a cached row lies. fp16: rank + rot halves, round to nearest even. fp8: vLLM's fp8_ds_mla row, as Basalt writes it:
/// `rank` E4M3 codes of the latent rounded to BF16, a power-of-two FP32 scale for each 128 of them (the least one that is
/// at least max(largest / 448, 1e-4)), then the rotated values as BF16. FP16 is the default of every runtime here: the
/// checkpoint names no K/V rounding. FP8 changes output (a flag of the model).
enum class Row : uint8_t { fp16, fp8 };
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t row_bytes(Row r, int rank, int rot) {
    return r == Row::fp16 ? static_cast<size_t>(rank + rot) * 2 : static_cast<size_t>(rank) + static_cast<size_t>(rank / 128) * 4 + static_cast<size_t>(rot) * 2;
}

struct Cache {
    uint8_t* rows = nullptr;
    Row row = Row::fp16;
    int ring = 0;             ///< cells of a ring, position p at cell p % ring; 0: position p at cell p
};

/// The cache rows of `rows` rows: kv [rows][ld] holds rank latent values then rot values; the latent is normed
/// (x / sqrt(mean x^2 + eps) * norm_w), the rest rotated at pos[r]. Row r goes to the cell of position pos[r].
void store(const Shape& s, const float* kv, int64_t ld, const float* norm_w, const int32_t* pos, int rows, const Cache& c, void* stream);

/// Rotates `s.rot` values of every head of every row: head h of row r reads in + r * in_row + h * in_head and writes
/// out + r * out_row + h * out_head, at position pos[r]. With the per-head key product written at stride rank + rot
/// (heads_product.hpp) this completes a query row: out = qcur + rank. `out` may be `in`.
void rotate(const Shape& s, const float* in, int64_t in_head, int64_t in_row, const int32_t* pos, int rows, float* out, int64_t out_head, int64_t out_row, void* stream);

/// The cells each row attends: count[r] of them, from first[r] on in order (modulo the ring), or, where first[r] < 0,
/// those listed at list + r * stride.
struct Cells {
    const int32_t* first = nullptr;
    const int32_t* count = nullptr;
    const int32_t* list = nullptr;
    int stride = 0;
};

/// Device bytes of attend()'s scratch for calls of up to `rows` rows over at most `cells` cells each.
size_t attend_work_bytes(int heads, int cells, int rows);
/// out [rows][heads][rank] from q [rows][heads][rank + rot]. sinks [heads]. A block per row and kHeadGroup heads: the
/// scores (element i of a row adds to lane i % 32 with one FMA, the lanes pairwise at 16, 8, 4, 2, 1), the largest of them
/// and the sink, the weights exp(score - largest) and their sum (cell j to lane j % 256, lanes as above, the warps in
/// order, then + exp(sink - largest)), and the weighted sum cell after cell with one FMA each, divided by that sum.
void attend(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream);

/// attend() for the rows of a long prompt on FP16 tensor cores (mla_cores.cu): the same cells, sinks and outputs, with
/// the queries as two FP16 halves and the weights rounded to FP16 once. The values agree with attend() within a bound,
/// not bit for bit; a row still has the same bits in any call. Queries must lie within FP16's range (65,504).
/// Whether the current card and this cache take it: FP16 tensor cores (sm_75 and later) and FP16 rows.
bool attend_cores_ok(const Cache& c);
/// Its scratch: attend()'s and a float for each row and head, so one buffer of this size serves both.
size_t attend_cores_work_bytes(int heads, int cells, int rows);
void attend_cores(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream);

// ---- host references (host pointers, double precision inside) -----------------------------------------------------------

/// Value e of a cached row as the kernels read it.
float row_value_host(const uint8_t* row, Row format, int rank, int rot, int e);
/// One E4M3 code (bias 7, no infinities; 448 is the largest) and back: round to nearest even, saturating.
uint8_t e4m3_encode_host(float v);
float e4m3_decode_host(uint8_t code);
/// A row before it is rounded into the cache: rank + rot doubles. pos3: t, h, w (text: the position three times).
void row_reference(const Shape& s, const float* kv, const float* norm_w, const int32_t pos3[3], double* row);
/// attend() over a cache in host memory; pos, count, first and list as the card has them.
void attend_reference(const Shape& s, const uint8_t* cache_rows, Row format, int ring, const float* q, const int32_t* first, const int32_t* count, const int32_t* list,
                      int stride, const float* sinks, int rows, double* out);

}  // namespace basalt::oldgpu::mla
