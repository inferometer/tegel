// SPDX-License-Identifier: MIT
// IEEE-expf fused SwiGLU + block_q8_1_mmq quantization (compiled without -use_fast_math so expf and division match
// standalone IEEE SwiGLU bit-for-bit, while using __fdividef for the q8_1 scale to match quantize_mmq_q8_1 bit-for-bit).
#include "quantize.cuh"
#include "rounding.cuh"
#include <cstdint>
#include <type_traits>

namespace {

static __device__ __forceinline__ float exact_swiglu_val(float g, float u, float limit, float sg, float su, float sd,
                                                         bool has_tails) {
    if (has_tails) {
        g *= sg;
        u *= su;
    }
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float h = g / (1.0f + expf(-g)) * u;
    return has_tails ? h * sd : h;
}

template <mmq_q8_1_ds_layout ds_layout, bool kTails>
static __global__ void swiglu_clamped_quantize_exact_mmq_q8_1(
        const float * __restrict__ gate, const float * __restrict__ up, void * __restrict__ vy,
        const int64_t ne00, const int64_t ne0, const int ne1, const float limit,
        const uint8_t * const * __restrict__ tail_ptrs, const uint8_t * __restrict__ tail_blobs,
        const size_t tail_stride, const size_t tail_off, const int32_t * __restrict__ tail_bounds, const int tail_n) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;

    const int64_t r = blockIdx.x;
    float sg = 1.0f, su = 1.0f, sd = 1.0f;
    if constexpr (kTails) {
        int q = 0;
        while (q + 1 < tail_n && tail_bounds[q + 1] <= r) ++q;
        const uint8_t * base = tail_ptrs ? tail_ptrs[q] : (tail_blobs + (size_t) q * tail_stride);
        const float * s = (const float *) (base + tail_off);
        sg = s[0];
        su = s[1];
        sd = s[2];
    }

    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < ne00) {
        float4 gv, uv;
        if (up == nullptr) {
            const float4 * row4 = (const float4 *) (gate + r * 2 * ne00);
            gv = row4[i0 / 4];
            uv = row4[(ne00 + i0) / 4];
        } else {
            gv = ((const float4 *) (gate + r * ne00))[i0 / 4];
            uv = ((const float4 *) (up + r * ne00))[i0 / 4];
        }
        xi.x = exact_swiglu_val(gv.x, uv.x, limit, sg, su, sd, kTails);
        xi.y = exact_swiglu_val(gv.y, uv.y, limit, sg, su, sd, kTails);
        xi.z = exact_swiglu_val(gv.z, uv.z, limit, sg, su, sd, kTails);
        xi.w = exact_swiglu_val(gv.w, uv.w, limit, sg, su, sd, kTails);
    }

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float d = 0.0f;
    char4 q = make_char4(0, 0, 0, 0);
    if (amax > 0.0f) {
        float d_inv = __fdividef(127.0f, amax);
        d = __fdividef(1.0f, d_inv);
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            if (d > basalt::kernels::kHalfMax) {
                d = basalt::kernels::kHalfMax;
                d_inv = __fdividef(1.0f, d);
            }
        }
        q.x = mmq_q8_clamp(xi.x * d_inv);
        q.y = mmq_q8_clamp(xi.y * d_inv);
        q.z = mmq_q8_clamp(xi.z * d_inv);
        q.w = mmq_q8_clamp(xi.w * d_inv);
    }

    float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int isum = (int) q.x + (int) q.y + (int) q.z + (int) q.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFF, isum, offset, WARP_SIZE);
        }
        sum = d * (float) isum;
    }

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;
    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;
    const int64_t ib      = k_block * ne1 + r;

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs / 4] = q;

    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs / 16] = __float2half(basalt::kernels::q8_1_finite(sum));
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs / 64] = __float2half(basalt::kernels::q8_1_finite(d));
            }
        }
    } else if (iqs % 32 == 0) {
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y[ib].ds4[iqs / 32] = basalt::kernels::q8_1_ds(d, sum);
        } else {
            y[ib].d4[iqs / 32]  = d;
        }
    }
}

// ---- rows a stage computes, rounded without a pass through memory: the bytes quantize_mmq_q8_1 writes for them -------------

__device__ __forceinline__ float silu(const float v) { return v / (1.0f + expf(-v)); }

// silu(gate) * up of a row's 512 values, as quantize_mmq_q8_1 divides them: a thread has four neighbours.
template <mmq_q8_1_ds_layout ds_layout>
__global__ void swiglu_quantize_mmq_q8_1(const float * __restrict__ gate, const float * __restrict__ up, block_q8_1_mmq * __restrict__ y, const int cols, const int rows) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4, r = blockIdx.x;
    float v[4] = {};
    if (i0 < cols) {
        const float4 g = *(const float4 *) (gate + r * cols + i0), u = *(const float4 *) (up + r * cols + i0);
        v[0] = silu(g.x) * u.x, v[1] = silu(g.y) * u.y, v[2] = silu(g.z) * u.z, v[3] = silu(g.w) * u.w;
    }
    uint32_t most = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) most = max(most, basalt::kernels::magnitude_bits(v[i]));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) most = max(most, __shfl_xor_sync(0xFFFFFFFF, most, offset, WARP_SIZE));
    float d, d_inv;
    const bool codes = mmq_group_scale<ds_layout, false>(most, d, d_inv);
    signed char q[4] = {};
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (codes) q[i] = mmq_code<false>(v[i], d_inv);
        sum += q[i];
    }
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4)
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
    block_q8_1_mmq & b = y[i0 / QK8_1_MMQ * rows + r];
    const int at = (int) (i0 % QK8_1_MMQ);
    ((char4 *) b.qs)[at / 4] = make_char4(q[0], q[1], q[2], q[3]);
    if (at % 32 == 0) mmq_store_scale<ds_layout>(b, at / 32, d, d * (float) sum);
}

constexpr int kNormHead = 128;   // values of a head, and of a block of codes
static_assert(kNormHead == QK8_1_MMQ);

// y normed, times norm_w and the activation of z: a warp has a head of a row, its four groups are the lanes' four values.
template <mmq_q8_1_ds_layout ds_layout>
__global__ void gated_norm_quantize_mmq_q8_1(const float * __restrict__ y, const float * __restrict__ z, const float * __restrict__ norm_w, block_q8_1_mmq * __restrict__ to,
                                             const int64_t rows, const int heads, const bool gate_silu, const float eps) {
    constexpr int kGroups = kNormHead / 32;
    const int64_t item = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (item >= rows * heads) return;
    const int64_t r = item / heads;
    const int lane = threadIdx.x % 32;
    float v[kGroups], part = 0.0f;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        v[g] = y[item * kNormHead + 32 * g + lane];
        part += v[g] * v[g];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) part += __shfl_down_sync(0xFFFFFFFF, part, offset);
    const float scale = rsqrtf(__shfl_sync(0xFFFFFFFF, part, 0) / (float) kNormHead + eps);
    float d[kGroups], total[kGroups];
    uint32_t word = 0;   // this lane's code of each group
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const float zv = z[item * kNormHead + 32 * g + lane];
        v[g] = ((v[g] * scale) * norm_w[32 * g + lane]) * (gate_silu ? silu(zv) : 1.0f / (1.0f + expf(-zv)));
        uint32_t most = basalt::kernels::magnitude_bits(v[g]);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) most = max(most, __shfl_xor_sync(0xFFFFFFFF, most, offset, WARP_SIZE));
        float d_inv;
        int sum = mmq_group_scale<ds_layout, false>(most, d[g], d_inv) ? mmq_code<false>(v[g], d_inv) : 0;
        word |= (uint32_t) (sum & 255) << 8 * g;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4)
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        total[g] = d[g] * (float) sum;
    }
    // four neighbouring lanes hold four codes of each group; lane g of them takes group g's
    uint32_t other = __shfl_xor_sync(0xFFFFFFFF, word, 2, WARP_SIZE);
    word = lane & 2 ? (word & 0xffff0000u) | other >> 16 : (word & 0xffffu) | other << 16;
    other = __shfl_xor_sync(0xFFFFFFFF, word, 1, WARP_SIZE);
    word = lane & 1 ? (word & 0xff00ff00u) | (other >> 8 & 0x00ff00ffu) : (word & 0x00ff00ffu) | (other & 0x00ff00ffu) << 8;
    block_q8_1_mmq & b = to[(item - r * heads) * rows + r];
    ((uint32_t *) b.qs)[8 * (lane & 3) + lane / 4] = word;
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
        if (lane == g) mmq_store_scale<ds_layout>(b, g, d[g], total[g]);
}

// Calls launch(layout) for a layout whose scales are 32 values' each; false for the other.
template <class Launch>
bool with_groups_of_32(const ggml_type type_x, Launch launch) {
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:  launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{}); return true;
        case MMQ_Q8_1_DS_LAYOUT_DS4: launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{}); return true;
        default: return false;
    }
}

}  // namespace

bool swiglu_quantize_mmq_q8_1_cuda(const float * gate, const float * up, void * vy, const ggml_type type_x, const int64_t cols, const int64_t padded, const int64_t rows,
                                   cudaStream_t stream) {
    GGML_ASSERT(cols % 4 == 0 && padded % (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0);
    const dim3 grid((unsigned) rows, (unsigned) (padded / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ)));
    return with_groups_of_32(type_x, [&](auto layout) {
        swiglu_quantize_mmq_q8_1<decltype(layout)::value><<<grid, CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 0, stream>>>(gate, up, (block_q8_1_mmq *) vy, (int) cols, (int) rows);
    });
}

bool gated_norm_quantize_mmq_q8_1_cuda(const float * y, const float * z, const float * norm_w, void * vy, const ggml_type type_x, const int64_t rows, const int64_t heads,
                                       const bool gate_silu, const float eps, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const unsigned blocks = (unsigned) ((rows * heads + kThreads / 32 - 1) / (kThreads / 32));
    return with_groups_of_32(type_x, [&](auto layout) {
        gated_norm_quantize_mmq_q8_1<decltype(layout)::value><<<blocks, kThreads, 0, stream>>>(y, z, norm_w, (block_q8_1_mmq *) vy, rows, (int) heads, gate_silu, eps);
    });
}

void swiglu_clamped_quantize_exact_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, const ggml_type type_x,
        const int64_t ne00, const int64_t ne0, const int64_t rows, const float limit,
        const uint8_t * const * tail_ptrs, const uint8_t * tail_blobs, const size_t tail_stride, const size_t tail_off,
        const int32_t * tail_bounds, const int tail_n, cudaStream_t stream) {
    if (rows <= 0 || ne00 <= 0) return;
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);
    const int64_t block_num_y = (ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks((unsigned) rows, (unsigned) block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const bool has_tails = tail_n > 0 && (tail_n == 1 || tail_bounds != nullptr) &&
                           (tail_ptrs != nullptr || tail_blobs != nullptr);
    auto launch = [&](auto layout_tag) {
        constexpr mmq_q8_1_ds_layout L = decltype(layout_tag)::value;
        if (has_tails) {
            swiglu_clamped_quantize_exact_mmq_q8_1<L, true><<<num_blocks, block_size, 0, stream>>>(
                gate, up, vy, ne00, ne0, (int) rows, limit, tail_ptrs, tail_blobs, tail_stride, tail_off, tail_bounds, tail_n);
        } else {
            swiglu_clamped_quantize_exact_mmq_q8_1<L, false><<<num_blocks, block_size, 0, stream>>>(
                gate, up, vy, ne00, ne0, (int) rows, limit, nullptr, nullptr, 0, 0, nullptr, 0);
        }
    };
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:   launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{}); break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:  launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{}); break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6: launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{}); break;
    }
}
