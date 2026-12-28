// src/oldgpu/head_shortlist.cu - see head_shortlist.hpp.
#include "oldgpu/head_shortlist.hpp"

#include "basalt/backend/types.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "oldgpu/row_tile.cuh"
#include "oldgpu/top_logits.hpp"

#include <cfloat>
#include <cmath>

namespace basalt::oldgpu {
namespace {

constexpr int kBlock = 256, kBlockBytes = 210;   // of Q6_K: 128 bytes of low bits, 64 of high ones, 16 scales, an FP16 step

/// x to 8 bits, one block a row; step[row]: the value of 1. A lane of the estimate has a word of high bits, which are 4 values
/// 32 apart for each place: they lie side by side here.
__global__ void code_kernel(const float* x, int cols, int8_t* codes, float* step) {
    const float* v = x + static_cast<int64_t>(blockIdx.x) * cols;
    __shared__ float most[256];
    const int t = threadIdx.x;
    float m = 0.0f;
    for (int i = t; i < cols; i += 256) m = fmaxf(m, fabsf(v[i]));
    most[t] = m;
    for (int half = 128; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) most[t] = fmaxf(most[t], most[t + half]);
    }
    __syncthreads();
    const float one = fmaxf(most[0], FLT_MIN) / 127.0f;
    for (int i = t; i < cols; i += 256) {
        const int at = (i & ~127) + ((i & 31) >> 2) * 16 + ((i & 127) >> 5) * 4 + (i & 3);
        codes[static_cast<int64_t>(blockIdx.x) * cols + at] = static_cast<int8_t>(rintf(v[i] / one));
    }
    if (t == 0) step[blockIdx.x] = one;
}

constexpr int kEstimateThreads = 256, kInTurn = 8;   // rows a warp takes one after the other
constexpr int kAhead = 4;                            // blocks of a half warp read at once
constexpr int kHeld = 32768;                         // bytes of codes in shared memory at most

/// A weight by its high bits h: its step times 16 h + 7.5 - 32, the middle of what the low bits add. A warp a row, half of it a
/// block, a word of high bits a lane; twice the value fits int8. The codes lie in shared memory: [V][blocks][16].
template <int V>
__global__ void estimate_kernel(const uint8_t* w, int64_t row_bytes, int n_out, int blocks, const uint4* codes, const float* step, float* out) {
    extern __shared__ uint4 held[];
    for (int i = threadIdx.x; i < V * blocks * (kBlock / 16); i += kEstimateThreads) held[i] = codes[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, half = lane >> 4, word = lane & 15, side = 8 * ((word >> 2) & 1);
    for (int i = 0; i < kInTurn; ++i) {
        const int r = (blockIdx.x * (kEstimateThreads / 32) + threadIdx.x / 32) * kInTurn + i;
        if (r >= n_out) return;
        const uint8_t* const row = w + r * row_bytes;
        float sum[V] = {};
        for (int first = half; first < blocks; first += 2 * kAhead) {
            uint32_t high[kAhead], scales[kAhead][2], d[kAhead];
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                const int b = first + 2 * a;
                const uint8_t* const at = row + kBlockBytes * (b < blocks ? b : first) + 128;
                high[a] = row::u32_2(at + 4 * word);
                scales[a][0] = row::u32_2(at + 64 + 8 * (word >> 3)), scales[a][1] = row::u32_2(at + 68 + 8 * (word >> 3));
                d[a] = row::u16(at + 80);
            }
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                const int b = first + 2 * a;
                if (b >= blocks) break;
                int part[V] = {};
                uint4 x[V];
#pragma unroll
                for (int k = 0; k < V; ++k) x[k] = held[(k * blocks + b) * (kBlock / 16) + word];
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const uint32_t twice = (((((z == 3 ? high[a] >> 1 : high[a] << (5 - 2 * z)) & 0x60606060u) | 0x80808080u) - 0x31313131u) ^ 0x80808080u);
                    const int s = static_cast<int8_t>(scales[a][z >> 1] >> (16 * (z & 1) + side));
#pragma unroll
                    for (int k = 0; k < V; ++k)
                        part[k] += s * DP4A(static_cast<int>(twice), static_cast<int>(z == 0 ? x[k].x : z == 1 ? x[k].y : z == 2 ? x[k].z : x[k].w), 0);
                }
                const float f = row::half(d[a]);
#pragma unroll
                for (int k = 0; k < V; ++k) sum[k] = fmaf(f, static_cast<float>(part[k]), sum[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < V; ++k) {
#pragma unroll
            for (int off = 16; off > 0; off /= 2) sum[k] += __shfl_down_sync(0xFFFFFFFFu, sum[k], off);
            if (lane == 0) out[static_cast<int64_t>(k) * n_out + r] = sum[k] * 0.5f * step[k];
        }
    }
}

constexpr int kScoreThreads = 128, kStretch = 2048, kDealt = 32, kBestRoom = top_room(HeadShortlist::kBest);

/// Estimates to scores. A block lists those of its kStretch rows that some row of x asks for, then eight threads take one each.
/// Likely tokens lie close together, so the rows are dealt out to the blocks, kDealt at a time.
template <int V, bool Round>
__global__ void score_kernel(const uint8_t* w, int64_t row_bytes, int n_out, int n_in, const float* x, const TopLogit* best, float margin, float* out) {
    __shared__ uint16_t listed[kStretch];
    __shared__ int count;
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    const auto row_of = [&](int i) { return (i / kDealt * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)) * kDealt + i % kDealt; };
    for (int i = threadIdx.x; i < kStretch; i += kScoreThreads) {
        const int r = row_of(i);
        if (r >= n_out) break;
        bool wanted = false;   // also where a value is not a number
#pragma unroll
        for (int k = 0; k < V; ++k) wanted |= !(out[static_cast<int64_t>(k) * n_out + r] < best[k * kBestRoom].value - margin);
        if (wanted) {
            listed[atomicAdd(&count, 1)] = static_cast<uint16_t>(i);
        } else {
#pragma unroll
            for (int k = 0; k < V; ++k) out[static_cast<int64_t>(k) * n_out + r] = -FLT_MAX;
        }
    }
    __syncthreads();
    const int n = count;
    const float* xk[V];
#pragma unroll
    for (int k = 0; k < V; ++k) xk[k] = x + static_cast<int64_t>(k) * n_in;
    for (int at = threadIdx.x / row::kRowThreads; at / (kScoreThreads / row::kRowThreads) * (kScoreThreads / row::kRowThreads) < n; at += kScoreThreads / row::kRowThreads) {
        const int r = row_of(listed[min(at, n - 1)]);
        const uint8_t* const one[1] = {w + r * row_bytes};
        float s[1][V];
        row::dot_tile<backend::QuantFormat::Q6_K, 1, V, Round>(one, xk, n_in, s);
        if (threadIdx.x % row::kRowThreads != 0 || at >= n) continue;
#pragma unroll
        for (int k = 0; k < V; ++k) out[static_cast<int64_t>(k) * n_out + r] = s[0][k];
    }
}

// the buffers, one behind the other
constexpr uint64_t kSteps = 16 * HeadShortlist::kMostRows;
constexpr uint64_t kScratch = sizeof(float) * kTopScratch * HeadShortlist::kMostRows;
constexpr uint64_t kList = (sizeof(TopLogit) * kBestRoom * HeadShortlist::kMostRows + 15) / 16 * 16;

struct Call {
    cudaStream_t s;
    const uint8_t* w;
    int64_t row_bytes;
    bool as_bf16;
    int n_out, n_in;
    const float* x;
    float margin;
    float* out;
    uint8_t* room;
};

template <int V>
cudaError_t launch(const Call& c) {
    auto* const step = reinterpret_cast<float*>(c.room);
    auto* const scratch = reinterpret_cast<float*>(c.room + kSteps);
    auto* const best = reinterpret_cast<TopLogit*>(c.room + kSteps + kScratch);
    uint8_t* const codes = c.room + kSteps + kScratch + kList;
    const auto blocks_of = [&](int rows) { return static_cast<unsigned>((c.n_out + rows - 1) / rows); };
    code_kernel<<<V, 256, 0, c.s>>>(c.x, c.n_in, reinterpret_cast<int8_t*>(codes), step);
    estimate_kernel<V><<<blocks_of(kEstimateThreads / 32 * kInTurn), kEstimateThreads, static_cast<size_t>(V * c.n_in), c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in / kBlock,
                                                                                              reinterpret_cast<const uint4*>(codes), step, c.out);
    if (const cudaError_t e = top_cut(c.out, V, c.n_out, HeadShortlist::kBest, best, scratch, c.s); e != cudaSuccess) return e;
    (c.as_bf16 ? score_kernel<V, true> : score_kernel<V, false>)<<<blocks_of(kStretch), kScoreThreads, 0, c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in, c.x, best, c.margin, c.out);
    return cudaGetLastError();
}

}  // namespace

bool HeadShortlist::takes(int type, int64_t n_out, int64_t n_in) {
    return type == static_cast<int>(backend::QuantFormat::Q6_K) && n_in > 0 && n_in % kBlock == 0 && kMostRows * n_in <= kHeld && n_out >= kStretch && n_out <= kTopCols;
}
uint64_t HeadShortlist::bytes(int64_t n_in) { return kSteps + kScratch + kList + static_cast<uint64_t>(kMostRows * n_in); }
cudaError_t HeadShortlist::open(int64_t n_in) {
    close();
    return cudaMalloc(reinterpret_cast<void**>(&room_), bytes(n_in));
}
void HeadShortlist::close() {
    if (room_ != nullptr) (void) cudaFree(room_);
    room_ = nullptr;
}

cudaError_t HeadShortlist::run(cudaStream_t s, const uint8_t* w, bool as_bf16, int n_out, int n_in, const float* x, int rows, float margin, float* out) {
    const Call c{s, w, static_cast<int64_t>(n_in / kBlock) * kBlockBytes, as_bf16, n_out, n_in, x, margin, out, room_};
    switch (room_ != nullptr ? rows : 0) {
        case 1: return launch<1>(c);
        case 2: return launch<2>(c);
        case 3: return launch<3>(c);
        case 4: return launch<4>(c);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace basalt::oldgpu
