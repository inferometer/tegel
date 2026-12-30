// src/oldgpu/gqa_part.cuh - what the kernels of gqa.cu and gqa_tile.cu share: a softmax cut into chunks of kKeys positions, and
// the kernel that puts a row's chunks together.
#pragma once

#include "oldgpu/gqa.hpp"
#include "oldgpu/warp_sums.cuh"

#include <cuda_runtime.h>

namespace basalt::oldgpu::gqa {
namespace {

/// The keys row r sees: [lo, hi).
struct Span {
    int64_t lo, hi;
};
__host__ __device__ __forceinline__ Span span_of(const Attend& a, int64_t r) {
    const int64_t pos = a.pos0 + r, lo = a.sh.window > 0 ? pos - a.sh.window + 1 : 0;
    return {lo > a.first ? lo : a.first, (a.last >= 0 ? a.last : pos) + 1};
}
/// A block's part of one row and key head: per query head the largest score, the sum of exp(score - largest), the values' sum.
template <int G>
struct Part {
    float m[G], l[G];
    float o[G][kDim];
};

/// A block a (query head, row), a thread a value: the chunks in the order of their keys, then the gate.
template <int G>
__global__ void merge_kernel(Attend a, int64_t c0, int chunks, const Part<G>* __restrict__ parts) {
    const int head = blockIdx.x, g = head % G, t = threadIdx.x;
    const size_t r = blockIdx.y, at = (r * a.sh.n_head + head) * kDim + t;
    const Span see = span_of(a, r);
    const Part<G>* p = parts + (r * a.sh.n_kv + head / G) * chunks - c0;
    float top = -INFINITY, l = 0.0f, o = 0.0f;
    for (int64_t c = see.lo / kKeys; c <= (see.hi - 1) / kKeys; ++c) top = fmaxf(top, p[c].m[g]);
    for (int64_t c = see.lo / kKeys; c <= (see.hi - 1) / kKeys; ++c) {
        const float f = expf(p[c].m[g] - top);
        l = fmaf(f, p[c].l[g], l);
        o = fmaf(f, p[c].o[g][t], o);
    }
    a.out[at] = a.gate ? o / l / (1.0f + expf(-a.gate[at])) : o / l;
}

}  // namespace
}  // namespace basalt::oldgpu::gqa
