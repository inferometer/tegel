// src/oldgpu/gdn.cu - see gdn.hpp.
#include "oldgpu/gdn.hpp"

#include <stdexcept>
#include <string>

namespace basalt::oldgpu::gdn {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("gdn ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
/// The sum of the warp's values, on every lane.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

/// A thread a channel; it reads kAhead rows at once, for they and not the arithmetic take the time.
__global__ void conv_kernel(const float* __restrict__ taps, const float* __restrict__ raw, const float* __restrict__ history, int rows, int channels,
                            float* __restrict__ h) {
    constexpr int kAhead = 8, H = kTaps - 1;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float4 w = reinterpret_cast<const float4*>(taps)[c];
    float x[H + kAhead];
#pragma unroll
    for (int i = 0; i < H; ++i) x[i] = history[i * channels + c];
    for (int t = 0; t < rows; t += kAhead) {
        const int n = min(kAhead, rows - t);
#pragma unroll
        for (int i = 0; i < kAhead; ++i) x[H + i] = i < n ? raw[static_cast<size_t>(t + i) * channels + c] : 0.0f;
#pragma unroll
        for (int i = 0; i < kAhead; ++i)
            if (i < n) h[static_cast<size_t>(t + i) * channels + c] = silu(fmaf(x[i + 3], w.w, fmaf(x[i + 2], w.z, fmaf(x[i + 1], w.y, x[i] * w.x))));
#pragma unroll
        for (int i = 0; i < H; ++i) x[i] = x[kAhead + i];
    }
}

/// A warp a head of a row.
__global__ void norm_kernel(float* __restrict__ h, int channels, int heads, int items, float eps) {
    const int item = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (item >= items) return;
    float4& own = reinterpret_cast<float4*>(h + static_cast<size_t>(item / heads) * channels + item % heads * kDim)[lane];
    const float4 v = own;
    const float inv = 1.0f / sqrtf(warp_sum(fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)))) + eps);
    own = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
}

__global__ void history_kernel(const float* raw, const float* before, int rows, int channels, float* after) {
    constexpr int H = kTaps - 1;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float x[H];
#pragma unroll
    for (int i = 0; i < H; ++i) x[i] = rows + i < H ? before[(rows + i) * channels + c] : raw[static_cast<size_t>(rows + i - H) * channels + c];
#pragma unroll
    for (int i = 0; i < H; ++i) after[i * channels + c] = x[i];
}

constexpr int kColumns = 32;   ///< state columns of a block

/// A block 32 columns of a head's state, a thread a column, which stays in registers for all rows. One walk over it applies a
/// row's update, adds up the row's output and the next row's S k. Rows ahead are read early, q and k into a ring.
template <bool Out>
__global__ void __launch_bounds__(kColumns) scan_kernel(Shape s, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, const float* __restrict__ h,
                                                        const float* __restrict__ ab, const float* before, float* after, int rows, float* __restrict__ o) {
    __shared__ float4 ring[4][2][kDim / 4];   // [row % 4][k, q]
    const int c = threadIdx.x, head = blockIdx.y, j = blockIdx.x * kColumns + c, kh = head % s.k_heads;
    const size_t channels = static_cast<size_t>(2 * s.k_heads + s.v_heads) * kDim, step = static_cast<size_t>(s.v_heads) * kDim, at = static_cast<size_t>(head) * kDim + j;
    const float dt = dt_bias[head], sa = ssm_a[head], scale = 1.0f / sqrtf(static_cast<float>(kDim));
    struct Ahead { float k[kDim / kColumns], q[kDim / kColumns]; };
    const auto fetch = [&](int t) {
        Ahead x;
        const float* row = h + min(t, rows - 1) * channels;
#pragma unroll
        for (int i = 0; i < kDim / kColumns; ++i) x.k[i] = row[(s.k_heads + kh) * kDim + c + kColumns * i], x.q[i] = Out ? row[kh * kDim + c + kColumns * i] : 0.0f;
        return x;
    };
    const auto keep = [&](int t, const Ahead& x) {
#pragma unroll
        for (int i = 0; i < kDim / kColumns; ++i) {
            reinterpret_cast<float*>(ring[t & 3][0])[c + kColumns * i] = x.k[i];
            if constexpr (Out) reinterpret_cast<float*>(ring[t & 3][1])[c + kColumns * i] = x.q[i];
        }
    };
    struct Row { float v, a, b; };
    const auto inputs = [&](int t) {
        t = min(t, rows - 1);
        return Row{h[t * channels + (2 * s.k_heads + head) * kDim + j], ab[(2 * t) * s.v_heads + head], ab[(2 * t + 1) * s.v_heads + head]};
    };
    float st[kDim];
#pragma unroll
    for (int r = 0; r < kDim; ++r) st[r] = before[r * step + at];
    Row in = inputs(0);
    {
        const Ahead x0 = fetch(0), x1 = fetch(1);
        keep(0, x0), keep(1, x1);
    }
    __syncthreads();
    float sk = 0.0f;
#pragma unroll
    for (int r = 0; r < kDim; r += 4) {
        const float4 e = ring[0][0][r / 4];
        sk = fmaf(st[r + 3], e.w, fmaf(st[r + 2], e.z, fmaf(st[r + 1], e.y, fmaf(st[r], e.x, sk))));
    }
    for (int t = 0; t < rows; ++t) {
        const Ahead ahead = fetch(t + 2);
        const Row next = inputs(t + 1);
        const float decay = expf(softplus(in.a + dt) * sa), delta = (in.v - decay * sk) * sigmoid(in.b);
        const float4 *k = ring[t & 3][0], *q = ring[t & 3][1], *kn = ring[(t + 1) & 3][0];
        float sum = 0.0f;
        sk = 0.0f;
#pragma unroll
        for (int r = 0; r < kDim; r += 4) {
            const float4 kt = k[r / 4], qt = q[r / 4], nt = kn[r / 4];
            const auto one = [&](int u, float ke, float qe, float ne) {
                const float n = fmaf(decay, st[r + u], ke * delta);
                st[r + u] = n;
                if constexpr (Out) sum = fmaf(n, qe, sum);
                sk = fmaf(n, ne, sk);
            };
            one(0, kt.x, qt.x, nt.x), one(1, kt.y, qt.y, nt.y), one(2, kt.z, qt.z, nt.z), one(3, kt.w, qt.w, nt.w);
        }
        if constexpr (Out) o[t * step + at] = sum * scale;
        in = next;
        keep(t + 2, ahead);   // over row t - 2, which no thread reads any more
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kDim; ++r) after[r * step + at] = st[r];
}

/// A warp a head of a row.
__global__ void close_kernel(const float* __restrict__ norm, const float* __restrict__ z, int items, float eps, float* __restrict__ y) {
    const int item = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (item >= items) return;
    float4& own = reinterpret_cast<float4*>(y + static_cast<size_t>(item) * kDim)[lane];
    const float4 v = own, g = reinterpret_cast<const float4*>(z + static_cast<size_t>(item) * kDim)[lane], n = reinterpret_cast<const float4*>(norm)[lane];
    const float inv = 1.0f / sqrtf(warp_sum(fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)))) / static_cast<float>(kDim) + eps);
    own = make_float4(v.x * inv * n.x * silu(g.x), v.y * inv * n.y * silu(g.y), v.z * inv * n.z * silu(g.z), v.w * inv * n.w * silu(g.w));
}

unsigned blocks(int n, int per) { return static_cast<unsigned>((n + per - 1) / per); }

}  // namespace

void inputs(const Shape& s, const Weights& w, const float* raw, const float* history, int rows, float* h, cudaStream_t st) {
    if (rows <= 0) return;
    const int heads = 2 * s.k_heads, items = rows * heads;
    conv_kernel<<<blocks(s.channels(), kThreads), kThreads, 0, st>>>(w.taps, raw, history, rows, s.channels(), h);
    norm_kernel<<<blocks(items, kThreads / 32), kThreads, 0, st>>>(h, s.channels(), heads, items, s.eps);
    check("inputs");
}

void history(const Shape& s, const float* raw, const float* before, int rows, float* after, cudaStream_t st) {
    if (rows <= 0) return;
    history_kernel<<<blocks(s.channels(), kThreads), kThreads, 0, st>>>(raw, before, rows, s.channels(), after);
    check("history");
}

void scan(const Shape& s, const Weights& w, const float* h, const float* ab, const float* before, float* after, int rows, float* o, cudaStream_t st) {
    if (rows <= 0) return;
    const dim3 grid(kDim / kColumns, static_cast<unsigned>(s.v_heads));
    if (o != nullptr) scan_kernel<true><<<grid, kColumns, 0, st>>>(s, w.dt, w.ssm_a, h, ab, before, after, rows, o);
    else scan_kernel<false><<<grid, kColumns, 0, st>>>(s, w.dt, w.ssm_a, h, ab, before, after, rows, o);
    check("scan");
}

void close(const Shape& s, const Weights& w, const float* z, int rows, float* y, cudaStream_t st) {
    if (rows <= 0) return;
    close_kernel<<<blocks(rows * s.v_heads, kThreads / 32), kThreads, 0, st>>>(w.norm, z, rows * s.v_heads, s.eps, y);
    check("close");
}

}  // namespace basalt::oldgpu::gdn
