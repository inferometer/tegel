// src/models/mistral5/oldgpu/prompt_scan.cu - the DeltaProduct's recurrence over a prompt's rows.
//
// gdp_scan takes a sum over a warp for every step of every row. Here four threads hold a row of the state in registers,
// and one walk over it applies all steps of a token, adds up the token's output and starts the next token's products with
// its keys. The steps follow from the products with the state before them: S_j . k_j = decay S . k_j + sum d_i k_i . k_j.
#include "models/mistral5/oldgpu/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::oldgpu {
namespace {

constexpr int kThreads = 128, kWarps = kThreads / 32;
constexpr int kPart = 4;                       ///< threads that share a row of the state
constexpr int kBlockV = kThreads / kPart;      ///< state rows of a block
constexpr int kGroups = kGdpK / 4 / kPart;     ///< of four values, a thread's
static_assert(kGdpK == kThreads && kGdpV % kBlockV == 0);

__device__ __forceinline__ float part_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

/// Two blocks a head. conv, ab and state as gdp_scan's.
template <int N>
__global__ void __launch_bounds__(kThreads) prompt_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                                               float* __restrict__ state, int rows, int heads, float* __restrict__ out) {
    constexpr int kPairs = N * (N - 1) / 2;
    __shared__ float4 ring[4][N + 1][kGdpK / 4];               // [row % 4][k_0.., q]
    __shared__ float gram[4][kPairs + 1][kWarps];              // k_i . k_j, i < j, a warp's part each
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, part = lane % kPart;
    const int h = blockIdx.x / (kGdpV / kBlockV), v = blockIdx.x % (kGdpV / kBlockV) * kBlockV + warp * (32 / kPart) + lane / kPart;
    const int64_t qc = static_cast<int64_t>(heads) * kGdpK, kc = qc * N, cols = qc + kc + static_cast<int64_t>(heads) * N * kGdpV;

    // the rows ahead: value t of the keys and the query, for the ring; the thread's own inputs, in registers
    struct Ahead { float x[N + 1]; };
    const auto fetch = [&](int r) {
        Ahead a;
        const float* row = conv + min(r, rows - 1) * cols;
#pragma unroll
        for (int j = 0; j < N; ++j) a.x[j] = row[qc + (static_cast<int64_t>(h) * N + j) * kGdpK + t];
        a.x[N] = row[static_cast<int64_t>(h) * kGdpK + t];
        return a;
    };
    const auto keep = [&](int r, const Ahead& a) {
#pragma unroll
        for (int j = 0; j <= N; ++j) reinterpret_cast<float*>(ring[r & 3][j])[t] = a.x[j];
        int g = 0;
#pragma unroll
        for (int j = 1; j < N; ++j)
#pragma unroll
            for (int i = 0; i < j; ++i, ++g) {
                const float s = warp_sum(a.x[i] * a.x[j]);
                if (lane == 0) gram[r & 3][g][warp] = s;
            }
    };
    struct Row { float v[N], beta[N], decay; };
    const auto inputs = [&](int r) {
        r = min(r, rows - 1);
        Row x;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            x.v[j] = conv[r * cols + qc + kc + (static_cast<int64_t>(h) * N + j) * kGdpV + v];
            x.beta[j] = ab[r * ld_ab + heads + h * N + j];
        }
        x.decay = ab[r * ld_ab + h];
        return x;
    };

    float s[kGroups][4], p[N];
    float4* own = reinterpret_cast<float4*>(state + (static_cast<int64_t>(h) * kGdpV + v) * kGdpK);
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        const float4 x = own[i * kPart + part];
        s[i][0] = x.x, s[i][1] = x.y, s[i][2] = x.z, s[i][3] = x.w;
    }
    Row in = inputs(0);
    {
        const Ahead a = fetch(0), b = fetch(1);
        keep(0, a), keep(1, b);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < N; ++j) p[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < kGroups; ++i)
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float4 k = ring[0][j][i * kPart + part];
            p[j] = fmaf(s[i][3], k.w, fmaf(s[i][2], k.z, fmaf(s[i][1], k.y, fmaf(s[i][0], k.x, p[j]))));
        }
    const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpK));
    for (int r = 0; r < rows; ++r) {
        const Ahead ahead = fetch(r + 2);
        const Row next = inputs(r + 1);
        float d[N];
        int g = 0;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = in.decay * part_sum(p[j]);
#pragma unroll
            for (int i = 0; i < j; ++i, ++g) {
                float kk = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) kk += gram[r & 3][g][w];
                sk = fmaf(d[i], kk, sk);
            }
            d[j] = in.beta[j] * (in.v[j] - sk);
            p[j] = 0.0f;
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < kGroups; ++i) {
            const int at = i * kPart + part;
            float n[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) n[u] = in.decay * s[i][u];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = ring[r & 3][j][at];
                n[0] = fmaf(d[j], k.x, n[0]), n[1] = fmaf(d[j], k.y, n[1]), n[2] = fmaf(d[j], k.z, n[2]), n[3] = fmaf(d[j], k.w, n[3]);
            }
            const float4 q = ring[r & 3][N][at];
            o = fmaf(n[3], q.w, fmaf(n[2], q.z, fmaf(n[1], q.y, fmaf(n[0], q.x, o))));
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = ring[(r + 1) & 3][j][at];
                p[j] = fmaf(n[3], k.w, fmaf(n[2], k.z, fmaf(n[1], k.y, fmaf(n[0], k.x, p[j]))));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) s[i][u] = n[u];
        }
        o = part_sum(o);
        if (part == 0) out[(static_cast<int64_t>(r) * heads + h) * kGdpV + v] = o * qscale;
        in = next;
        keep(r + 2, ahead);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kGroups; ++i) own[i * kPart + part] = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
}

}  // namespace

void prompt_scan(const float* conv, const float* ab, int64_t ld_ab, float* state, int rows, const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const auto run = [&](auto kernel) { kernel<<<s.heads * (kGdpV / kBlockV), kThreads, 0, (cudaStream_t) stream>>>(conv, ab, ld_ab, state, rows, s.heads, out); };
    switch (s.n) {
        case 1: run(prompt_scan_kernel<1>); break;
        case 2: run(prompt_scan_kernel<2>); break;
        case 3: run(prompt_scan_kernel<3>); break;
        case 4: run(prompt_scan_kernel<4>); break;
        default: throw std::runtime_error("mistral5 prompt_scan: 1 to 4 Householder steps");
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("mistral5 prompt_scan: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5::oldgpu
