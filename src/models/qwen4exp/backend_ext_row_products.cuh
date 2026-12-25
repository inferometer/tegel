// src/models/qwen4exp/backend_ext_row_products.cuh - row_products' kernel: the products of a layer for one
// to four tokens.  Every sum keeps its order and every product its rounding.
#pragma once

#include "models/qwen4exp/backend_ext_row_products.hpp"

#include "models/qwen4exp/backend_ext_matrix.hpp"
#include "oldgpu/row_spans_k.cuh"
#include "oldgpu/row_tile.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace row = basalt::oldgpu::row;
namespace {

using backend::QuantFormat;

template <bool Ahead, int V>
__device__ __forceinline__ void product_dot(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    // One token's Q8_0 rows before sm_70: alone dot()'s tile is the faster form, among all the types of this kernel the slower.
    if constexpr (row::kBeforeSm70 && V == 1) {
        if (p.fmt == QuantFormat::Q8_0)
            return p.as_bf16 ? row::dot_spans<QuantFormat::Q8_0, Ahead, true>(w, x, p.cols, s)
                             : row::dot_spans<QuantFormat::Q8_0, Ahead, false>(w, x, p.cols, s);
    }
    if (p.as_bf16)
        return p.fmt == QuantFormat::Q8_0 ? row::dot<QuantFormat::Q8_0, Ahead, true>(w, x, p.cols, s)
                                          : row::dot<QuantFormat::Q6_K, Ahead, true>(w, x, p.cols, s);
    switch (p.fmt) {
#define Q4_FORMAT_CASE(F) \
    case QuantFormat::F: return row::dot<QuantFormat::F, Ahead>(w, x, p.cols, s);
        QWEN4_DENSE_FORMATS(Q4_FORMAT_CASE)
#undef Q4_FORMAT_CASE
        default: break;
    }
}

/// The same for the types of QWEN4_RARE_DENSE_FORMATS.
template <bool Ahead, int V>
__device__ __forceinline__ void product_dot_rare(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    switch (p.fmt) {
#define Q4_FORMAT_CASE(F) \
    case QuantFormat::F: return row::dot<QuantFormat::F, Ahead>(w, x, p.cols, s);
        QWEN4_RARE_DENSE_FORMATS(Q4_FORMAT_CASE)
#undef Q4_FORMAT_CASE
        default: break;
    }
}

template <int V>
__device__ __forceinline__ void product_dot_lanes(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    switch (p.fmt) {
        case QuantFormat::F32: return row::dot_lanes<QuantFormat::F32>(w, x, p.cols, s);
        case QuantFormat::F16: return row::dot_lanes<QuantFormat::F16>(w, x, p.cols, s);
        case QuantFormat::BF16: return row::dot_lanes<QuantFormat::BF16>(w, x, p.cols, s);
        default:
            return p.as_bf16 ? row::dot_lanes<QuantFormat::Q8_0, true>(w, x, p.cols, s) : row::dot_lanes<QuantFormat::Q8_0>(w, x, p.cols, s);
    }
}

constexpr QuantFormat kAnyFormat = QuantFormat::Unknown;

/// Block `block` of a product with V tokens: kProductRows consecutive rows.  Posts that join rows give a warp all the
/// rows they join.  Only: the product's format where the kernel knows it, Round: its as_bf16.
template <int V, bool Ahead, bool Rare, QuantFormat Only = kAnyFormat, bool Round = false>
__device__ __forceinline__ void run_product(const RowProduct& p, int block, bool lanes) {
    const int tid = threadIdx.x;
    if (p.post == RowPost::SwiGlu || p.post == RowPost::Copy) {
        const int i = block * kProductThreads + tid;
        if (i >= p.rows) return;
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const float v = p.x[k * p.x_stride + i];
            p.out[k * p.out_stride + i] = p.post == RowPost::Copy ? v : math::silu(v) * p.aux[k * p.aux_stride + i];
        }
        return;
    }
    const float* x[V];
#pragma unroll
    for (int k = 0; k < V; ++k) x[k] = p.x + p.token[k] * static_cast<int64_t>(p.x_stride);
    float s[V];
    if (!Rare && lanes) {
        const int r = block * kLaneRows + (tid >> 5);
        if constexpr (Only == kAnyFormat) product_dot_lanes(p, x, r < p.rows ? r : 0, s);
        else if constexpr (row::kBlockElems<Only> == 1)
            row::dot_lanes<Only>(static_cast<const uint8_t*>(p.data) + (r < p.rows ? r : 0) * p.row_bytes, x, p.cols, s);
        if (r >= p.rows || (tid & 31) != 0) return;
#pragma unroll
        for (int k = 0; k < V; ++k) p.out[k * p.out_stride + r] = p.post == RowPost::ScaledSilu ? math::silu(s[k] * p.scale) : s[k];
        return;
    }
    const int i = block * kProductRows + tid / row::kRowThreads;
    int r = i;
    if (p.post == RowPost::HcMix) r = i / 4 + (i & 3) * (p.rows / 4);
    const bool live = i < p.rows;
    if constexpr (Only != kAnyFormat) {
        // With few registers in use the compiler puts dot_spans' loads of the activations just before their use, each to be waited for.
        const uint8_t* const w[1] = {static_cast<const uint8_t*>(p.data) + (live ? r : 0) * p.row_bytes};
        if constexpr (Ahead) row::dot_tile<Only, 1, V, Round>(w, x, p.cols, reinterpret_cast<float (&)[1][V]>(s));
        else row::dot_spans<Only, false, Round>(w[0], x, p.cols, s);
    } else if constexpr (Rare) product_dot_rare<Ahead>(p, x, live ? r : 0, s);
    else product_dot<Ahead>(p, x, live ? r : 0, s);
    const int lane = tid & 31;
    const bool lead = live && (tid & (row::kRowThreads - 1)) == 0;
    if (p.post == RowPost::GdnConv) {
        if (!lead) return;
        const float* w = p.aux + r * kConvTaps;
        const float* h = p.state + r * (kConvTaps - 1);
        float h0 = h[0], h1 = h[1], h2 = h[2];
#pragma unroll
        for (int k = 0; k < V; ++k) {
            float sum = fmaf(h0, w[0], 0.0f);
            sum = fmaf(h1, w[1], sum);
            sum = fmaf(h2, w[2], sum);
            sum = fmaf(s[k], w[3], sum);
            h0 = h1, h1 = h2, h2 = s[k];
            p.out[k * p.out_stride + r] = math::silu(sum);
            if (p.raw != nullptr) p.raw[k * p.out_stride + r] = s[k];
        }
        float* to = (p.state_out != nullptr ? p.state_out : p.state) + r * (kConvTaps - 1);
        to[0] = h0, to[1] = h1, to[2] = h2;
        return;
    }
#pragma unroll
    for (int k = 0; k < V; ++k) {
        float* out = p.out + k * p.out_stride;
        switch (p.post) {
            case RowPost::Plain:
                if (lead) out[r] = s[k];
                break;
            case RowPost::ScaledSilu:
                if (lead) out[r] = math::silu(s[k] * p.scale);
                break;
            case RowPost::HcMix: {
                const float v = lead ? p.aux[k * p.aux_stride + r] : 0.0f, g = math::sigmoid(s[k]);
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    sum = fmaf(__shfl_down_sync(0xFFFFFFFFu, v, 8 * c), __shfl_down_sync(0xFFFFFFFFu, g, 8 * c), sum);
                if (live && lane == 0) out[r] = sum * p.scale;
                break;
            }
            default: break;
        }
    }
}

/// Products of up to V tokens each.  Rare: those of the types of QWEN4_RARE_DENSE_FORMATS, instead of all others.
template <int V, int P, bool Ahead, bool Rare = false>
__global__ void row_products_kernel(ProductsKernelArgs<P> a) {
    int k = 0;
    while (static_cast<int>(blockIdx.x) >= a.end[k]) ++k;
    const RowProduct& p = a.p[k];
    const int block = static_cast<int>(blockIdx.x) - (k > 0 ? a.end[k - 1] : 0);
    if constexpr (V >= 4)
        if (p.tokens == 4) return run_product<4, Ahead, Rare>(p, block, a.lanes[k]);
    if constexpr (V >= 3)
        if (p.tokens == 3) return run_product<3, Ahead, Rare>(p, block, a.lanes[k]);
    if constexpr (V >= 2)
        if (p.tokens == 2) return run_product<2, Ahead, Rare>(p, block, a.lanes[k]);
    run_product<1, Ahead, Rare>(p, block, a.lanes[k]);
}

}  // namespace
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
