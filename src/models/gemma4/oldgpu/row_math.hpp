// src/models/gemma4/oldgpu/row_math.hpp - the arithmetic of a row between Gemma 4's products, written once for the card and
// the host: every sum of products is an explicit FMA and every other step a single operation, so a compiler has nothing to
// contract and kernels.cu and kernels_host.cpp give the same bits (the rule of backend/common/expert_math.hpp, whose exp,
// tanh and GELU these use).
//
// A sum over a row: lane t of `lanes` adds the elements t, t + lanes, ... in rising order; the lanes are then added in
// warps of 32 by the tree v[i] += v[i ^ 16], ^ 8, ^ 4, ^ 2, ^ 1, and the warps in rising order from 0. lanes_total() is that
// on the host; on the card it is block_total() in kernels.cu.
#pragma once

#include "backend/common/expert_math.hpp"

#include <cstdint>

namespace basalt::models::gemma4::oldgpu::row {

using basalt::backend::expert_math::fma32;

inline constexpr int kLanes = 256;       ///< threads of a block that holds a row of the model's width
inline constexpr int kHeadLanes = 128;   ///< and of one that holds a head of 256 or 512 values

/// Lane `lane`'s share of the sum of squares of x[0..n).
EXPERT_HD inline float lane_squares(const float* x, int n, int lane, int lanes) {
    float s = 0.0f;
    for (int i = lane; i < n; i += lanes) s = fma32(x[i], x[i], s);
    return s;
}
/// Lane `lane`'s share of the dot product of w[0..n) and x[0..n).
EXPERT_HD inline float lane_dot(const float* w, const float* x, int n, int lane, int lanes) {
    float s = 0.0f;
    for (int i = lane; i < n; i += lanes) s = fma32(w[i], x[i], s);
    return s;
}
/// 1 / sqrt(mean of squares + eps) from the sum of squares of n values.
EXPERT_HD inline float inv_rms(float squares, int n, float eps) {
#if defined(__CUDA_ARCH__)
    return 1.0f / sqrtf(squares / static_cast<float>(n) + eps);
#else
    return 1.0f / std::sqrt(squares / static_cast<float>(n) + eps);
#endif
}
/// The feed-forward's sum before its norm: rms(mlp) * n1 + rms(routed) * n2, each inverse RMS given.
EXPERT_HD inline float ffn_sum(float mlp, float inv_mlp, float n1, float routed, float inv_routed, float n2) {
    return fma32(mlp * inv_mlp, n1, (routed * inv_routed) * n2);
}
/// A rotary angle's (cos, sin) from the two tables' entries (hi: the position's bits above the low 8; lo: the low 8).
EXPERT_HD inline void angle(float hi_cos, float hi_sin, float lo_cos, float lo_sin, float& c, float& s) {
    c = fma32(hi_cos, lo_cos, -(hi_sin * lo_sin));
    s = fma32(hi_sin, lo_cos, hi_cos * lo_sin);
}
/// The pair (a, b) = (dim i, dim i + hd / 2) turned by the angle.
EXPERT_HD inline void turn(float& a, float& b, float c, float s) {
    const float x = fma32(a, c, -(b * s));
    b = fma32(b, c, a * s);
    a = x;
}

/// The host's sum of `lanes` lane sums (a multiple of 32), in the card's order.
inline float lanes_total(const float* lane, int lanes) {
    float total = 0.0f;
    for (int w = 0; w < lanes / 32; ++w) {
        float v[32];
        for (int i = 0; i < 32; ++i) v[i] = lane[w * 32 + i];
        for (int o = 16; o; o >>= 1) {
            float n[32];
            for (int i = 0; i < 32; ++i) n[i] = v[i] + v[i ^ o];
            for (int i = 0; i < 32; ++i) v[i] = n[i];
        }
        total += v[0];
    }
    return total;
}

/// How a row at position `pos` divides its keys for the attention: tiles of 256 keys on the grid of absolute positions,
/// `per` tiles a part (a power of two, parts on the grid of tiles too), so that it has at most kParts parts. Everything
/// follows from the row's own first and last key, so its bits are the same in any call.
inline constexpr int kTile = 256;
inline constexpr int kParts = 64;
struct Parts {
    int64_t first = 0, last = -1;   ///< the keys' positions, both included
    int64_t part0 = 0;              ///< the first part's index on the grid of parts
    int per = 1, n = 0;
};
EXPERT_HD inline Parts parts_of(int64_t pos, int64_t seen, int window) {
    Parts p;
    p.last = seen >= 0 ? seen : pos;
    p.first = window > 0 && p.last - window + 1 > 0 ? p.last - window + 1 : 0;
    if (p.last < p.first) return p;
    const int64_t t0 = p.first / kTile, t1 = p.last / kTile;
    while (t1 / p.per - t0 / p.per + 1 > kParts) p.per *= 2;
    p.part0 = t0 / p.per;
    p.n = static_cast<int>(t1 / p.per - p.part0 + 1);
    return p;
}

}  // namespace basalt::models::gemma4::oldgpu::row
