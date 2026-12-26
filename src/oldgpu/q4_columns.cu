// src/oldgpu/q4_columns.cu - see q4_columns.hpp. A warp turns 128 rows of two blocks, which are nine words of a row. Row
// memory is read and written through shared memory; column memory directly, a thread its word of each of the 32 lanes.
#include "oldgpu/q4_columns.hpp"

#include "oldgpu/nibble_columns.cuh"

namespace basalt::oldgpu {
namespace {

constexpr int kRows = 128;   ///< of a warp's tile
constexpr int kWords = 9;    ///< of a tile's row: two blocks of 18 bytes
using nibble_columns::lanes_of;
using nibble_columns::rows_of;

/// Where a warp's tile lies in matrix blockIdx.y, and in it the 8 rows of a block a thread turns.
struct Spot {
    int row0, block0;        ///< the tile's
    int rows, code_word;     ///< the tile's rows; the thread's word of a lane's column
    int row, block;          ///< in the tile: rows row + of(0 .. 7) of block 0 or 1
    __device__ __forceinline__ explicit Spot(int n_out) {
        const int tall = (n_out + kRows - 1) / kRows, t = threadIdx.x & 15;
        row0 = blockIdx.x % tall * kRows, block0 = blockIdx.x / tall * 2, rows = min(kRows, n_out - row0);
        row = 32 * (t / 4) + 4 * (t & 3), block = threadIdx.x / 16, code_word = row0 / 8 + t;
    }
    __device__ __forceinline__ static int of(int k) { return k < 4 ? k : 12 + k; }
};
/// Words from one row to the next, from one lane to the next, from one block of a lane to the next.
struct Steps {
    size_t row, lane, block;
    __device__ __forceinline__ Steps(int n_out, int blocks)
        : row(static_cast<size_t>(blocks / 2) * kWords), lane(static_cast<size_t>(blocks) * (n_out / 8)), block(static_cast<size_t>(n_out / 8)) {}
};
/// The scales of rows `row` to row + 3 of a block and of the four 16 rows on: two words, and two more 8 words further.
__device__ __forceinline__ uint32_t* scales_of(uint8_t* scales, int n_out, int b, int row) {
    return reinterpret_cast<uint32_t*>(scales + (static_cast<size_t>(b) * n_out + row) * 2);
}

__global__ void to_rows_kernel(const uint8_t* __restrict__ columns, size_t from, uint8_t* __restrict__ rows, size_t to, int n_out, int blocks) {
    __shared__ uint32_t tile[kRows][kWords];
    const Spot at(n_out);
    const Steps step(n_out, blocks);
    const uint8_t* scales = columns + blockIdx.y * from;
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(scales + static_cast<size_t>(blocks) * n_out * 2) + at.code_word;
    if (at.row < at.rows) {
        const int b = at.block0 + at.block;
        uint32_t lane[32], row[8][4];
#pragma unroll
        for (int l = 0; l < 32; ++l) lane[l] = codes[l * step.lane + b * step.block];
        rows_of(lane, row);
        const uint32_t* sc = scales_of(const_cast<uint8_t*>(scales), n_out, b, at.row0 + at.row);
        const uint32_t scale[4] = {sc[0], sc[1], sc[8], sc[9]};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t* o = tile[at.row + Spot::of(k)];
            const uint32_t d = (scale[k >> 1] >> (16 * (k & 1))) & 0xffffu;
            if (at.block == 0) {   // bytes 0 to 17: the scale, then the codes half a word late
                o[0] = d | (row[k][0] << 16);
#pragma unroll
                for (int i = 1; i < 4; ++i) o[i] = (row[k][i - 1] >> 16) | (row[k][i] << 16);
                reinterpret_cast<uint16_t*>(o + 4)[0] = static_cast<uint16_t>(row[k][3] >> 16);
            } else {               // bytes 18 to 35: the other half of word 4, then whole words
                reinterpret_cast<uint16_t*>(o + 4)[1] = static_cast<uint16_t>(d);
#pragma unroll
                for (int i = 0; i < 4; ++i) o[5 + i] = row[k][i];
            }
        }
    }
    __syncthreads();
    uint32_t* out = reinterpret_cast<uint32_t*>(rows + blockIdx.y * to) + at.row0 * step.row + at.block0 / 2 * kWords;
    for (int i = threadIdx.x; i < at.rows * kWords; i += 32) out[(i / kWords) * step.row + i % kWords] = tile[i / kWords][i % kWords];
}

__global__ void to_columns_kernel(const uint8_t* __restrict__ rows, size_t from, uint8_t* __restrict__ columns, size_t to, int n_out, int blocks) {
    __shared__ uint32_t tile[kRows][kWords];
    const Spot at(n_out);
    const Steps step(n_out, blocks);
    const uint32_t* in = reinterpret_cast<const uint32_t*>(rows + blockIdx.y * from) + at.row0 * step.row + at.block0 / 2 * kWords;
    for (int i = threadIdx.x; i < at.rows * kWords; i += 32) tile[i / kWords][i % kWords] = in[(i / kWords) * step.row + i % kWords];
    __syncthreads();
    if (at.row >= at.rows) return;
    uint8_t* scales = columns + blockIdx.y * to;
    uint32_t* codes = reinterpret_cast<uint32_t*>(scales + static_cast<size_t>(blocks) * n_out * 2) + at.code_word;
    const int b = at.block0 + at.block;
    uint32_t lane[32], row[8][4], scale[4] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t* o = tile[at.row + Spot::of(k)];
        uint32_t d;
        if (at.block == 0) {
            d = o[0] & 0xffffu;
#pragma unroll
            for (int i = 0; i < 4; ++i) row[k][i] = (o[i] >> 16) | (o[i + 1] << 16);
        } else {
            d = o[4] >> 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) row[k][i] = o[5 + i];
        }
        scale[k >> 1] |= d << (16 * (k & 1));
    }
    lanes_of(row, lane);
#pragma unroll
    for (int l = 0; l < 32; ++l) codes[l * step.lane + b * step.block] = lane[l];
    uint32_t* sc = scales_of(scales, n_out, b, at.row0 + at.row);
    sc[0] = scale[0], sc[1] = scale[1], sc[8] = scale[2], sc[9] = scale[3];
}

dim3 grid(const Q4Shape& m, int n) {
    return dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows * (m.n_in / 64)), static_cast<unsigned>(n));
}

}  // namespace

cudaError_t q4_0_to_rows(cudaStream_t s, const Q4Shape& m, const uint8_t* columns, size_t columns_stride, uint8_t* rows, size_t rows_stride, int n) {
    to_rows_kernel<<<grid(m, n), 32, 0, s>>>(columns, columns_stride, rows, rows_stride, m.n_out, m.n_in / 32);
    return cudaGetLastError();
}
cudaError_t q4_0_to_columns(cudaStream_t s, const Q4Shape& m, const uint8_t* rows, size_t rows_stride, uint8_t* columns, size_t columns_stride, int n) {
    to_columns_kernel<<<grid(m, n), 32, 0, s>>>(rows, rows_stride, columns, columns_stride, m.n_out, m.n_in / 32);
    return cudaGetLastError();
}

void q4_0_to_columns(const Q4Shape& m, const uint8_t* rows, uint8_t* columns) {
    nibble_columns::to_columns(2, static_cast<size_t>(m.n_out), static_cast<size_t>(m.n_in / 32), rows, columns);
}

}  // namespace basalt::oldgpu
