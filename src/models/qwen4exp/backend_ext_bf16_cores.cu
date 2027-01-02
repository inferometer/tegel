// src/models/qwen4exp/backend_ext_bf16_cores.cu - see backend_ext_bf16_cores.hpp.
#include "models/qwen4exp/backend_ext_bf16_cores.hpp"

#include "models/qwen4exp/backend_ext_cores.cuh"
#include "oldgpu/load_kernels.hpp"

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using namespace cores;

constexpr int kSecond = kTileOut / 2;   ///< the tile's first output of a second matrix

/// Block (64 outputs, 128 rows, a part of the inputs of `steps` steps).  A thread copies 16 values of a row and 8 weights
/// a step.  `width`: the outputs a row of the work has, 0 when the block writes `out` itself.  Two matrices share the tile, half
/// each, as those of Basalt-Ampere's thin_kernel share a launch (ee422fe93, read at v0.12.0-ampere.3, MIT).
__global__ void __launch_bounds__(kThreads) bf16_cores_kernel(Bf16CoresArgs a, int steps, int width) {
    __shared__ Tile tile[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int o0 = blockIdx.x * kTileOut, r0 = blockIdx.y * kTileRows, first = blockIdx.z * steps;
    const int xrow = t >> 1, wrow = t >> 2, part = t & 3;
    const float4* xp = reinterpret_cast<const float4*>(a.x + static_cast<size_t>(min(r0 + xrow, a.rows - 1)) * a.n_in) + 4 * (t & 1);
    const bool second = a.w2 != nullptr && wrow >= kSecond;
    const uint4* wp = reinterpret_cast<const uint4*>((second ? a.w2 : a.w) + static_cast<size_t>(min(o0 + wrow - (second ? kSecond : 0), a.n_out - 1)) * a.n_in) + part;
    float4 x[4];
    uint4 w;
    const auto load = [&](int k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = xp[8 * k + i];
        w = wp[4 * k];
    };
    const auto store = [&](Tile& d) {
        uint32_t* xs = reinterpret_cast<uint32_t*>(d.x[xrow]) + 8 * (t & 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) xs[2 * i] = halves_within(x[i].x, x[i].y), xs[2 * i + 1] = halves_within(x[i].z, x[i].w);
        uint32_t* ws = reinterpret_cast<uint32_t*>(d.w[wrow]) + 4 * part;
        const uint32_t c[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) ws[i] = halves(__uint_as_float(c[i] << 16), __uint_as_float(c[i] & 0xffff0000u));
    };
    float acc[kTileOut / 8][4];
#pragma unroll
    for (int j = 0; j < kTileOut / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(first);
    for (int k = 0; k < steps; ++k) {
        Tile& cur = tile[k & 1];
        store(cur);
        if (k + 1 < steps) load(first + k + 1);
        __syncthreads();
        multiply(cur, acc);
    }
    const int g = lane >> 2, c = 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + warp * 16 + g + 8 * h;
        if (r >= a.rows) continue;
        if (width > 0) {
            float* to = a.work + (static_cast<size_t>(blockIdx.z) * a.rows + r) * width + o0 + c;
#pragma unroll
            for (int j = 0; j < kTileOut / 8; ++j) *reinterpret_cast<float2*>(to + 8 * j) = make_float2(acc[j][2 * h], acc[j][2 * h + 1]);
            continue;
        }
        float* to = a.out + static_cast<size_t>(r) * a.n_out + o0 + c;
#pragma unroll
        for (int j = 0; j < kTileOut / 8; ++j) {
            if (o0 + 8 * j + c < a.n_out) to[8 * j] = acc[j][2 * h];
            if (o0 + 8 * j + c + 1 < a.n_out) to[8 * j + 1] = acc[j][2 * h + 1];
        }
    }
}

/// out, and out2 behind it, from the parts' sums, added in their order: a thread an output of a row.
__global__ void bf16_cores_sum_kernel(Bf16CoresArgs a, int width, int segments) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t values = static_cast<int64_t>(a.rows) * a.n_out;
    const bool second = i >= values;
    if (second) i -= values;
    if (i >= values || (second && a.w2 == nullptr)) return;
    const int r = static_cast<int>(i / a.n_out), o = static_cast<int>(i - static_cast<int64_t>(r) * a.n_out);
    float sum = 0.0f;
    for (int s = 0; s < segments; ++s) sum += a.work[(static_cast<size_t>(s) * a.rows + r) * width + (second ? kSecond : 0) + o];
    (second ? a.out2 : a.out)[i] = sum;
}

}  // namespace

void bf16_cores_product(cudaStream_t stream, const Bf16CoresArgs& a) {
    const int segments = bf16_cores_segments(a.n_out, a.n_in), tiles = (a.n_out + kTileOut - 1) / kTileOut, width = segments > 1 ? tiles * kTileOut : 0;
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>((a.rows + kTileRows - 1) / kTileRows), static_cast<unsigned>(segments));
    bf16_cores_kernel<<<grid, kThreads, 0, stream>>>(a, a.n_in / kStep / segments, width);
    if (segments > 1)
        bf16_cores_sum_kernel<<<static_cast<unsigned>((static_cast<int64_t>(a.rows) * a.n_out * (a.w2 != nullptr ? 2 : 1) + kThreads - 1) / kThreads), kThreads, 0, stream>>>(a, width, segments);
}

void load_bf16_cores() { oldgpu::load_kernels(bf16_cores_kernel, bf16_cores_sum_kernel); }

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
