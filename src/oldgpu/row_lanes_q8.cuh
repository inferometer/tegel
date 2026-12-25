// src/oldgpu/row_lanes_q8.cuh - the dot products of a Q8_0 row before sm_70 with one lane to a thread.
//
// row_tile.cuh's dot() gives a warp four rows.  A matrix of few rows then keeps few threads busy, each waiting for its reads.
// Here a warp has one row, so four times the threads wait at once.  dot_lanes() does the same with a read for each code,
// which costs as much there as a read of four.
#pragma once

#include "oldgpu/row_dot.cuh"

namespace basalt::oldgpu::row {

/// Eight blocks, four pairs of 17 words: a scale, 32 codes and a scale over words 0 to 8, 32 codes in words 9 to 16. Thread l
/// reads for pair l & 3 the codes of its lane and its three neighbours, and the four threads turn their words around.
struct LaneSpanQ8 {
    static constexpr int kElems = 256, kBytes = 8 * 34;
    uint32_t even, odd, edge;   ///< after `share`: the codes of the thread's lane in blocks 0, 2, 4, 6 and in 1, 3, 5, 7
    ROW_FN void load(const uint8_t* p, int l) {
        const uint8_t* const pair = p + 68 * (l & 3);
        even = u32_cached(pair + (l & 28)), odd = u32_cached(pair + 36 + (l & 28)), edge = u32_cached(pair + 32);
    }
    /// scales[j]: the two of pair j.
    ROW_FN void share(int l, uint32_t (&scales)[4]) {
        const uint32_t mine = (even & 0xffffu) | (edge & 0xffff0000u);   // on threads 0 to 3
        const uint32_t after = __shfl_sync(0xFFFFFFFFu, even, (l + 4) & 31);
        even = turn(__funnelshift_rc(even, l >= 28 ? edge : after, 16), l), odd = turn(odd, l);
#pragma unroll
        for (int j = 0; j < 4; ++j) scales[j] = __shfl_sync(0xFFFFFFFFu, mine, j);
    }

private:
    /// Byte l & 3 of the words of the four threads that differ in the lowest two bits, in their order.
    ROW_FN static uint32_t turn(uint32_t v, int l) {
        uint32_t other = across(v, 2);
        v = l & 2 ? (other >> 16) | (v & 0xffff0000u) : (v & 0xffffu) | (other << 16);
        other = across(v, 1);
        return l & 1 ? ((other >> 8) & 0x00ff00ffu) | (v & 0xff00ff00u) : (v & 0x00ff00ffu) | ((other & 0x00ff00ffu) << 8);
    }
};

/// w . x of V tokens on thread 0 of the warp, each with dot()'s bits; cols a multiple of 256.  A span loads while the one
/// before it is summed, and a weight is decoded once for all tokens.
template <bool Round, int V>
ROW_FN void dot_lanes_q8(const uint8_t* w, const float* const (&x)[V], int cols, float (&a)[V]) {
    const int l = threadIdx.x & 31;
    LaneSpanQ8 next;
    float ahead[V][8];
#pragma unroll
    for (int k = 0; k < V; ++k) a[k] = 0.0f;
    const auto load = [&](int at) {
        next.load(w + at / 32 * 34, l);
#pragma unroll
        for (int k = 0; k < V; ++k)
#pragma unroll
            for (int g = 0; g < 8; ++g) ahead[k][g] = cached(x[k] + at + 32 * g + l);
    };
    load(0);
    for (int at = 0; at < cols; at += LaneSpanQ8::kElems) {
        LaneSpanQ8 s = next;
        float xs[V][8];
#pragma unroll
        for (int k = 0; k < V; ++k)
#pragma unroll
            for (int g = 0; g < 8; ++g) xs[k][g] = ahead[k][g];
        if (at + LaneSpanQ8::kElems < cols) load(at + LaneSpanQ8::kElems);
        uint32_t scales[4];
        s.share(l, scales);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float v = stored<Round>(half(scales[g >> 1] >> (16 * (g & 1))) * byte_s(g & 1 ? s.odd : s.even, g >> 1));
#pragma unroll
            for (int k = 0; k < V; ++k) a[k] = fmaf(v, xs[k][g], a[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < V; ++k)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[k] += __shfl_down_sync(0xFFFFFFFFu, a[k], off);
}

}  // namespace basalt::oldgpu::row
