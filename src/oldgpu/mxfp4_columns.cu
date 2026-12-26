// src/oldgpu/mxfp4_columns.cu - see mxfp4_columns.hpp. A warp turns 128 rows of 8 blocks. Row memory is read and written 8 bytes a
// thread, side by side, through shared memory; column memory directly, 64 neighbouring bytes of a lane at a time.
#include "oldgpu/mxfp4_columns.hpp"

#include "oldgpu/nibble_columns.cuh"

namespace basalt::oldgpu {
namespace {

constexpr int kRows = 128, kBlocks = 8;      ///< of a warp's tile
constexpr int kWords = kBlocks * 17 / 4;     ///< of a tile's row
using nibble_columns::lanes_of;
using nibble_columns::rows_of;

/// Where a warp's tile lies in matrix blockIdx.y, and in it the 8 rows of 4 blocks a thread turns.
struct Spot {
    int row0, block0;        ///< the tile's
    int rows, code_word;     ///< the tile's rows; the thread's word of a lane's column
    int row, block;          ///< in the tile: rows row + of(0 .. 7), blocks block to block + 3
    __device__ __forceinline__ explicit Spot(int n_out) {
        const int tall = (n_out + kRows - 1) / kRows, t = threadIdx.x & 15;
        row0 = blockIdx.x % tall * kRows, block0 = blockIdx.x / tall * kBlocks, rows = min(kRows, n_out - row0);
        row = 32 * (t / 4) + 4 * (t & 3), block = threadIdx.x / 16 * 4, code_word = row0 / 8 + t;
    }
    __device__ __forceinline__ static int of(int k) { return k < 4 ? k : 12 + k; }
};
/// Words from one row to the next, from one lane to the next, from one block of a lane to the next.
struct Steps {
    size_t row, lane, block;
    __device__ __forceinline__ Steps(int n_out, int blocks)
        : row(static_cast<size_t>(blocks / 4) * 17), lane(static_cast<size_t>(blocks) * (n_out / 8)), block(static_cast<size_t>(n_out / 8)) {}
};

__global__ void to_rows_kernel(const uint8_t* __restrict__ columns, size_t from, uint8_t* __restrict__ rows, size_t to, int n_out, int blocks) {
    __shared__ __align__(8) uint32_t tile[kRows][kWords];
    const Spot at(n_out);
    const Steps step(n_out, blocks);
    const uint8_t* scales = columns + blockIdx.y * from;
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(scales + static_cast<size_t>(blocks) * n_out) + at.code_word;
    if (at.row < at.rows) {
        uint32_t left[8] = {};
#pragma unroll
        for (int m = 0; m < 4; ++m) {   // a block is 17 bytes, so four of them end on a word
            const int b = at.block0 + at.block + m;
            uint32_t lane[32], row[8][4];
#pragma unroll
            for (int l = 0; l < 32; ++l) lane[l] = codes[l * step.lane + b * step.block];
            rows_of(lane, row);
            const uint32_t* sc = reinterpret_cast<const uint32_t*>(scales + static_cast<size_t>(b) * n_out + at.row0 + at.row);
            const uint32_t scale[2] = {sc[0], sc[4]};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t* o = tile[at.row + Spot::of(k)] + at.block / 4 * 17 + 4 * m;
                const uint32_t head = left[k] | (((scale[k >> 2] >> (8 * (k & 3))) & 255u) << (8 * m));
                if (m == 3) {
                    o[0] = head, o[1] = row[k][0], o[2] = row[k][1], o[3] = row[k][2], o[4] = row[k][3];
                } else {
                    const int up = 8 * (m + 1), down = 32 - up;
                    o[0] = head | (row[k][0] << up);
#pragma unroll
                    for (int i = 1; i < 4; ++i) o[i] = (row[k][i - 1] >> down) | (row[k][i] << up);
                    left[k] = row[k][3] >> down;
                }
            }
        }
    }
    __syncthreads();
    uint32_t* out = reinterpret_cast<uint32_t*>(rows + blockIdx.y * to) + at.row0 * step.row + at.block0 / 4 * 17;
    for (int i = threadIdx.x; i < at.rows * (kWords / 2); i += 32) {
        const int r = i / (kWords / 2), c = i % (kWords / 2);
        reinterpret_cast<uint2*>(out + r * step.row)[c] = reinterpret_cast<const uint2*>(tile[r])[c];
    }
}

__global__ void to_columns_kernel(const uint8_t* __restrict__ rows, size_t from, uint8_t* __restrict__ columns, size_t to, int n_out, int blocks) {
    __shared__ __align__(8) uint32_t tile[kRows][kWords];
    const Spot at(n_out);
    const Steps step(n_out, blocks);
    const uint32_t* in = reinterpret_cast<const uint32_t*>(rows + blockIdx.y * from) + at.row0 * step.row + at.block0 / 4 * 17;
    for (int i = threadIdx.x; i < at.rows * (kWords / 2); i += 32) {
        const int r = i / (kWords / 2), c = i % (kWords / 2);
        reinterpret_cast<uint2*>(tile[r])[c] = reinterpret_cast<const uint2*>(in + r * step.row)[c];
    }
    __syncthreads();
    if (at.row >= at.rows) return;
    uint8_t* scales = columns + blockIdx.y * to;
    uint32_t* codes = reinterpret_cast<uint32_t*>(scales + static_cast<size_t>(blocks) * n_out) + at.code_word;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int b = at.block0 + at.block + m;
        uint32_t lane[32], row[8][4], scale[2] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t* o = tile[at.row + Spot::of(k)] + at.block / 4 * 17 + 4 * m;
            const uint32_t w[5] = {o[0], o[1], o[2], o[3], o[4]};
            scale[k >> 2] |= ((w[0] >> (8 * m)) & 255u) << (8 * (k & 3));
            const int down = 8 * (m + 1);
#pragma unroll
            for (int i = 0; i < 4; ++i) row[k][i] = m == 3 ? w[i + 1] : (w[i] >> (down & 31)) | (w[i + 1] << ((32 - down) & 31));
        }
        lanes_of(row, lane);
#pragma unroll
        for (int l = 0; l < 32; ++l) codes[l * step.lane + b * step.block] = lane[l];
        uint32_t* sc = reinterpret_cast<uint32_t*>(scales + static_cast<size_t>(b) * n_out + at.row0 + at.row);
        sc[0] = scale[0], sc[4] = scale[1];
    }
}

dim3 grid(const Mxfp4Shape& m, int n) {
    return dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows * (m.n_in / 32 / kBlocks)), static_cast<unsigned>(n));
}

}  // namespace

cudaError_t mxfp4_to_rows(cudaStream_t s, const Mxfp4Shape& m, const uint8_t* columns, size_t columns_stride, uint8_t* rows, size_t rows_stride, int n) {
    to_rows_kernel<<<grid(m, n), 32, 0, s>>>(columns, columns_stride, rows, rows_stride, m.n_out, m.n_in / 32);
    return cudaGetLastError();
}
cudaError_t mxfp4_to_columns(cudaStream_t s, const Mxfp4Shape& m, const uint8_t* rows, size_t rows_stride, uint8_t* columns, size_t columns_stride, int n) {
    to_columns_kernel<<<grid(m, n), 32, 0, s>>>(rows, rows_stride, columns, columns_stride, m.n_out, m.n_in / 32);
    return cudaGetLastError();
}

void mxfp4_to_columns(const Mxfp4Shape& m, const uint8_t* rows, uint8_t* columns) {
    nibble_columns::to_columns(1, static_cast<size_t>(m.n_out), static_cast<size_t>(m.n_in / 32), rows, columns);
}

}  // namespace basalt::oldgpu
