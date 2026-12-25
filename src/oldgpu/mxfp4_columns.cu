// src/oldgpu/mxfp4_columns.cu - see mxfp4_columns.hpp. A warp turns 128 rows of 8 blocks. Row memory is read and written 8 bytes a
// thread, side by side, through shared memory; column memory directly, 64 neighbouring bytes of a lane at a time.
#include "oldgpu/mxfp4_columns.hpp"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace basalt::oldgpu {
namespace {

constexpr int kRows = 128, kBlocks = 8;      ///< of a warp's tile
constexpr int kWords = kBlocks * 17 / 4;     ///< of a tile's row
constexpr uint32_t kLow = 0x0f0f0f0fu;

/// Byte j of w[i] to byte i of w[j].
__device__ __forceinline__ void transpose(uint32_t (&w)[4]) {
    const uint32_t a = __byte_perm(w[0], w[1], 0x5140), b = __byte_perm(w[0], w[1], 0x7362);
    const uint32_t c = __byte_perm(w[2], w[3], 0x5140), d = __byte_perm(w[2], w[3], 0x7362);
    w[0] = __byte_perm(a, c, 0x5410), w[1] = __byte_perm(a, c, 0x7632);
    w[2] = __byte_perm(b, d, 0x5410), w[3] = __byte_perm(b, d, 0x7632);
}

/// A thread's 8 rows of a block, 16 bytes of codes each, from and to its word of each of the 32 lanes: rows 0 to 3 are the
/// low halves of the word's bytes, rows 4 to 7 the high ones.
__device__ __forceinline__ void rows_of(const uint32_t (&lane)[32], uint32_t (&row)[8][4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a[4] = {lane[4 * i], lane[4 * i + 1], lane[4 * i + 2], lane[4 * i + 3]};
        uint32_t b[4] = {lane[16 + 4 * i], lane[17 + 4 * i], lane[18 + 4 * i], lane[19 + 4 * i]};
        transpose(a), transpose(b);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            row[r][i] = (a[r] & kLow) | ((b[r] & kLow) << 4);
            row[4 + r][i] = ((a[r] >> 4) & kLow) | (b[r] & ~kLow);
        }
    }
}
__device__ __forceinline__ void lanes_of(const uint32_t (&row)[8][4], uint32_t (&lane)[32]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a[4], b[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            a[r] = (row[r][i] & kLow) | ((row[4 + r][i] & kLow) << 4);
            b[r] = ((row[r][i] >> 4) & kLow) | (row[4 + r][i] & ~kLow);
        }
        transpose(a), transpose(b);
#pragma unroll
        for (int l = 0; l < 4; ++l) lane[4 * i + l] = a[l], lane[16 + 4 * i + l] = b[l];
    }
}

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

#if defined(__SSE2__)
/// Byte j of v[i] to byte i of v[j].
void transpose16(__m128i (&v)[16]) {
    for (int round = 0; round < 4; ++round) {
        __m128i t[16];
        for (int i = 0; i < 8; ++i) t[2 * i] = _mm_unpacklo_epi8(v[i], v[i + 8]), t[2 * i + 1] = _mm_unpackhi_epi8(v[i], v[i + 8]);
        for (int i = 0; i < 16; ++i) v[i] = t[i];
    }
}
#endif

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
    const size_t blocks = static_cast<size_t>(m.n_in / 32), n_out = static_cast<size_t>(m.n_out), row_bytes = blocks * 17;
    uint8_t* codes = columns + blocks * n_out;
    for (size_t b = 0; b < blocks; ++b)
        for (size_t r = 0; r < n_out; r += 32) {
            const uint8_t* in = rows + r * row_bytes + b * 17;
            for (size_t i = 0; i < 32; ++i) columns[b * n_out + r + i] = in[i * row_bytes];
            const auto lane = [&](size_t l) { return codes + (l * blocks + b) * (n_out / 2) + r / 2; };
#if defined(__SSE2__)
            __m128i lo[16], hi[16];   // rows r to r + 15, and the 16 after them
            for (size_t i = 0; i < 16; ++i) {
                lo[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i * row_bytes + 1));
                hi[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + (16 + i) * row_bytes + 1));
            }
            transpose16(lo), transpose16(hi);
            const __m128i low = _mm_set1_epi8(0x0f);
            for (size_t l = 0; l < 16; ++l) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(lane(l)), _mm_or_si128(_mm_and_si128(lo[l], low), _mm_slli_epi16(_mm_and_si128(hi[l], low), 4)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(lane(16 + l)), _mm_or_si128(_mm_and_si128(_mm_srli_epi16(lo[l], 4), low), _mm_andnot_si128(low, hi[l])));
            }
#else
            for (size_t l = 0; l < 32; ++l)
                for (size_t j = 0; j < 16; ++j) {
                    const auto code = [&](size_t row) { return (in[row * row_bytes + 1 + l % 16] >> (l < 16 ? 0 : 4)) & 15; };
                    lane(l)[j] = static_cast<uint8_t>(code(j) | (code(16 + j) << 4));
                }
#endif
        }
}

}  // namespace basalt::oldgpu
