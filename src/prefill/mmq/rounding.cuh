// SPDX-License-Identifier: MIT
// src/prefill/mmq/rounding.cuh - how a group of 32 activations becomes 8-bit codes with a scale (block_q8_1_mmq): for the kernels
// that round rows they read and for those that round what they compute.
//
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp), ggml/src/ggml-cuda/quantize.cu.
// Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
//
// `kFastMath`: the file is compiled with -use_fast_math, which divides as __fdividef does and takes a subnormal value for zero.
// Without the flag the functions do both by hand, so the codes are the same.
#pragma once

#include "mmq.cuh"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cstdint>

constexpr uint32_t kLeastNormal = 0x00800000u;   // the bits of the smallest normal FP32 value

template <bool kFastMath>
static __device__ __forceinline__ float mmq_flushed(const float v) {
    return kFastMath || basalt::kernels::magnitude_bits(v) >= kLeastNormal ? v : copysignf(0.0f, v);
}

static __device__ __forceinline__ signed char mmq_q8_clamp(const float v) {
    const float r = roundf(v);
    return (signed char) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : isnan(r) ? 0.0f : r);
}

// The scale `d` of a group whose largest magnitude has the bits `most`, and the factor its values are multiplied by for their
// codes.  False: the codes are zeros, those of a group of zeros or of one with an infinite value or a NaN.
template <mmq_q8_1_ds_layout ds_layout, bool kFastMath>
static __device__ __forceinline__ bool mmq_group_scale(const uint32_t most, float & d, float & d_inv) {
    const auto divided = [](const float a, const float b) { return kFastMath ? a / b : __fdividef(a, b); };
    d = d_inv = 0.0f;
    if (most >= basalt::kernels::kNoNumber) {
        d = __uint_as_float(0x7fc00000u);   // its products are NaN, not a number that looks right
        return false;
    }
    if (most < kLeastNormal) {
        return false;
    }
    d_inv = divided(127.0f, __uint_as_float(most));
    d = divided(1.0f, d_inv);
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        if (d > basalt::kernels::kHalfMax) {
            d = basalt::kernels::kHalfMax;
            d_inv = divided(1.0f, d);
        }
    }
    d = mmq_flushed<kFastMath>(d);
    return true;
}

template <bool kFastMath>
static __device__ __forceinline__ signed char mmq_code(const float v, const float d_inv) {
    return mmq_q8_clamp(mmq_flushed<kFastMath>(v) * d_inv);
}

// The scale of group `g` of a block, and beside it for DS4 the sum of the group's rounded values.
template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void mmq_store_scale(block_q8_1_mmq & b, const int g, const float d, const float sum) {
    static_assert(ds_layout != MMQ_Q8_1_DS_LAYOUT_D2S6, "its scale is 64 values'");
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        b.ds4[g] = basalt::kernels::q8_1_ds(d, sum);
    } else {
        b.d4[g] = d;
    }
}
