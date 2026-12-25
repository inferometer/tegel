// src/models/nemotronh/oldgpu/mamba.cu - the Mamba-2 mixer; see kernels.hpp.
//
// The recurrence is run row by row and never blocked: a head's state of 8192 values lies in the registers of two blocks for
// all of a call's rows, so a row costs its arithmetic and the reads of its inputs, not a pass over the state in memory.
// Every row runs the same operations in the same order, so how the rows divide into calls does not change a bit.
#include "models/nemotronh/oldgpu/kernels.hpp"

#include "backend/common/expert_math.hpp"
#include "models/nemotronh/oldgpu/launch.hpp"

#include <cuda_runtime.h>

namespace basalt::models::nemotronh::oldgpu {
namespace {

namespace em = backend::expert_math;

/// exp from FMAs only: the same bits on every card.
__device__ __forceinline__ float exp32(float y) {
    y = fminf(fmaxf(y, em::kExpLo), em::kExpHi);
    const float n = rintf(y * em::kLog2e);
    const float r = fmaf(n, -em::kLn2Lo, fmaf(n, -em::kLn2Hi, y));
    return em::exp_poly(r) * em::pow2(static_cast<int32_t>(n));
}
__device__ __forceinline__ float softplus(float x) { return x > 30.0f ? x : log1pf(exp32(x)); }

// ---- the scan's inputs ------------------------------------------------------------------------------------------------

constexpr int kInThreads = 256;

/// Blocks 0..n - 2 of a row convolve kInThreads columns each, the last one makes the heads' steps. A lone row also moves the
/// history past itself.
__global__ void inputs_kernel(const float* __restrict__ proj, MambaWeights w, int inner, int cols, int heads, int width,
                              float* __restrict__ history, int rows, float* __restrict__ in, float* __restrict__ steps) {
    const int r = blockIdx.y;
    const float* row = proj + static_cast<size_t>(r) * width;
    if (blockIdx.x + 1 == gridDim.x) {
        const int h = threadIdx.x;
        if (h >= heads) return;
        const float dt = softplus(row[inner + cols + h] + w.dt_bias[h]);
        reinterpret_cast<float2*>(steps)[static_cast<size_t>(r) * heads + h] = make_float2(exp32(dt * w.a[h]), dt);
        return;
    }
    const int c = blockIdx.x * kInThreads + threadIdx.x;
    if (c >= cols) return;
    const auto at = [&](int i) { return i < 0 ? history[static_cast<size_t>(i + kTaps - 1) * cols + c] : proj[static_cast<size_t>(i) * width + inner + c]; };
    const float4 taps = reinterpret_cast<const float4*>(w.conv)[c];
    const float x0 = at(r - 3), x1 = at(r - 2), x2 = at(r - 1), x3 = at(r);
    const float y = fmaf(taps.w, x3, fmaf(taps.z, x2, fmaf(taps.y, x1, taps.x * x0)));
    in[static_cast<size_t>(r) * cols + c] = em::silu(y + w.conv_bias[c]);
    if (rows == 1) history[c] = x1, history[cols + c] = x2, history[2 * static_cast<size_t>(cols) + c] = x3;
}

__global__ void history_kernel(const float* __restrict__ proj, int inner, int cols, int width, float* __restrict__ history, int rows) {
    const int c = blockIdx.x * kInThreads + threadIdx.x;
    if (c >= cols) return;
    float x[kTaps - 1];
#pragma unroll
    for (int i = 0; i < kTaps - 1; ++i) {
        const int from = rows - (kTaps - 1) + i;
        x[i] = from < 0 ? history[static_cast<size_t>(from + kTaps - 1) * cols + c] : proj[static_cast<size_t>(from) * width + inner + c];
    }
#pragma unroll
    for (int i = 0; i < kTaps - 1; ++i) history[static_cast<size_t>(i) * cols + c] = x[i];
}

// ---- the scan ---------------------------------------------------------------------------------------------------------

constexpr int kThreads = 128;
constexpr int kPart = 4;                      ///< threads that share a row of the state
constexpr int kBlockDim = kThreads / kPart;   ///< state rows of a block
constexpr int kFours = kState / 4 / kPart;    ///< of the values a thread holds
static_assert(kThreads == kState && kHeadDim % kBlockDim == 0);

/// kHeadDim / kBlockDim blocks a head.
__global__ void __launch_bounds__(kThreads) scan_kernel(const float* __restrict__ in, const float* __restrict__ steps, const float* __restrict__ d,
                                                        int heads, int groups, float* __restrict__ state, int rows, float* __restrict__ out) {
    __shared__ float4 ring[2][2][kState / 4];   // [row % 2][B, C]
    constexpr int kBlocks = kHeadDim / kBlockDim;
    const int t = threadIdx.x, lane = t & 31, part = lane % kPart;
    const int h = blockIdx.x / kBlocks, v = blockIdx.x % kBlocks * kBlockDim + (t >> 5) * (32 / kPart) + lane / kPart;
    const int inner = heads * kHeadDim, cols = inner + 2 * groups * kState, g = h / (heads / groups);

    // value t of the row's B and C, for the ring; the thread's own inputs, in registers
    struct Row {
        float b, c, x, decay, dt;
    };
    const auto fetch = [&](int r) {
        r = min(r, rows - 1);
        const float* row = in + static_cast<size_t>(r) * cols;
        const float2 s = reinterpret_cast<const float2*>(steps)[static_cast<size_t>(r) * heads + h];
        return Row{row[inner + g * kState + t], row[inner + (groups + g) * kState + t], row[h * kHeadDim + v], s.x, s.y};
    };
    const auto keep = [&](int r, const Row& a) {
        reinterpret_cast<float*>(ring[r & 1][0])[t] = a.b;
        reinterpret_cast<float*>(ring[r & 1][1])[t] = a.c;
    };
    float4* own = reinterpret_cast<float4*>(state) + (static_cast<size_t>(h) * kHeadDim + v) * (kState / 4) + part;
    float4 s[kFours];
#pragma unroll
    for (int i = 0; i < kFours; ++i) s[i] = own[i * kPart];
    const float skip = d[h];
    Row now = fetch(0), next = fetch(1);
    keep(0, now);
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        const Row later = fetch(r + 2);
        const float dx = now.dt * now.x;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < kFours; ++i) {
            const float4 b = ring[r & 1][0][i * kPart + part], c = ring[r & 1][1][i * kPart + part];
            float4& x = s[i];
            x.x = fmaf(dx, b.x, now.decay * x.x), x.y = fmaf(dx, b.y, now.decay * x.y);
            x.z = fmaf(dx, b.z, now.decay * x.z), x.w = fmaf(dx, b.w, now.decay * x.w);
            o.x = fmaf(x.x, c.x, o.x), o.y = fmaf(x.y, c.y, o.y), o.z = fmaf(x.z, c.z, o.z), o.w = fmaf(x.w, c.w, o.w);
        }
        float y = (o.x + o.z) + (o.y + o.w);
        y += __shfl_xor_sync(0xffffffffu, y, 1);
        y += __shfl_xor_sync(0xffffffffu, y, 2);
        if (part == 0) out[static_cast<size_t>(r) * inner + h * kHeadDim + v] = fmaf(skip, now.x, y);
        if (r + 1 == rows) break;
        keep(r + 1, next);
        now = next, next = later;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kFours; ++i) own[i * kPart] = s[i];
}

// ---- the gated norm ---------------------------------------------------------------------------------------------------

constexpr int kNormThreads = 128;
static_assert(kNormGroup == 4 * kNormThreads);

/// A block a group of a row.
__global__ void gate_norm_kernel(float* __restrict__ y, const float* __restrict__ proj, int width, int inner, const float* __restrict__ w, float eps) {
    const size_t r = blockIdx.y;
    const int at = blockIdx.x * kNormGroup + threadIdx.x * 4;
    float4* mine = reinterpret_cast<float4*>(y + r * inner + at);
    const float4 z = *reinterpret_cast<const float4*>(proj + r * width + at), n = *reinterpret_cast<const float4*>(w + at);
    float4 x = *mine;
    x.x *= em::silu(z.x), x.y *= em::silu(z.y), x.z *= em::silu(z.z), x.w *= em::silu(z.w);
    __shared__ float sums[kNormThreads / 32];
    const float square = block_sum(fmaf(x.w, x.w, fmaf(x.z, x.z, fmaf(x.y, x.y, x.x * x.x))), sums);
    const float inv = 1.0f / sqrtf(square / static_cast<float>(kNormGroup) + eps);
    *mine = make_float4(x.x * inv * n.x, x.y * inv * n.y, x.z * inv * n.z, x.w * inv * n.w);
}

}  // namespace

void mamba_inputs(const float* proj, const MambaWeights& w, const MambaShape& s, float* history, int rows, float* in, float* steps, void* stream) {
    if (rows <= 0) return;
    if (s.heads > kInThreads) throw std::runtime_error("nemotronh: too many Mamba heads");
    const cudaStream_t q = static_cast<cudaStream_t>(stream);
    const unsigned blocks = static_cast<unsigned>((s.conv() + kInThreads - 1) / kInThreads);
    inputs_kernel<<<dim3(blocks + 1, static_cast<unsigned>(rows)), kInThreads, 0, q>>>(proj, w, s.inner(), s.conv(), s.heads, s.proj(), history, rows, in, steps);
    if (rows > 1) history_kernel<<<blocks, kInThreads, 0, q>>>(proj, s.inner(), s.conv(), s.proj(), history, rows);
    launched("mamba_inputs");
}

void mamba_scan(const float* in, const float* steps, const float* d, const MambaShape& s, float* state, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    const unsigned blocks = static_cast<unsigned>(s.heads * (kHeadDim / kBlockDim));
    scan_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(in, steps, d, s.heads, s.groups, state, rows, out);
    launched("mamba_scan");
}

void mamba_gate_norm(float* y, const float* proj, const float* w, float eps, const MambaShape& s, int rows, void* stream) {
    if (rows <= 0) return;
    if (s.inner() % kNormGroup != 0) throw std::runtime_error("nemotronh: the Mamba norm takes groups of 512 values");
    const dim3 grid(static_cast<unsigned>(s.inner() / kNormGroup), static_cast<unsigned>(rows));
    gate_norm_kernel<<<grid, kNormThreads, 0, static_cast<cudaStream_t>(stream)>>>(y, proj, s.proj(), s.inner(), w, eps);
    launched("mamba_gate_norm");
}

}  // namespace basalt::models::nemotronh::oldgpu
