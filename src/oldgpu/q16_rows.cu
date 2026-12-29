// src/oldgpu/q16_rows.cu - see q16_rows.hpp.
#include "oldgpu/q16_rows.hpp"

#include "basalt/kernels/q8_1_finite.hpp"
#include "oldgpu/q8_block.cuh"

#include <algorithm>

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;

constexpr int kSpan = row::kSpan, kGroup = row::kGroup, kWarps = 4, kMost = 32639;

/// A warp rounds a span of a row: a thread 8 values, four threads a group.
__global__ void q16_codes_kernel(const float* __restrict__ x, int n_in, Q16Codes to) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * n_in;
    const int s = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kSpan, lane = threadIdx.x & 31, quarter = lane & 3;
    if (s >= n_in) return;
    const float4 a = reinterpret_cast<const float4*>(x + row + s)[2 * lane], b = reinterpret_cast<const float4*>(x + row + s)[2 * lane + 1];
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t bits = 0;   // infinity and NaN are the largest, and the group's scale is then no number either
#pragma unroll
    for (int i = 0; i < 8; ++i) bits = max(bits, basalt::kernels::magnitude_bits(v[i]));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 1)), bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 2));
    const float most = __uint_as_float(bits);
    const float to_code = most > 0.0f ? static_cast<float>(kMost) / most : 0.0f;
    uint32_t h[2] = {}, l[2] = {};
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = min(kMost, max(-kMost, static_cast<int>(rintf(v[i] * to_code))));   // the quotient can round up
        sum += c;
        h[i >> 2] |= (static_cast<uint32_t>((c + 128) >> 8) & 255u) << (8 * (i & 3)), l[i >> 2] |= (static_cast<uint32_t>(c) & 255u) << (8 * (i & 3));
    }
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    const int other = __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    const int64_t group = (row + s) / kGroup + (lane >> 2);
    const float d = most / static_cast<float>(kMost);
    uint4* g = to.groups + group * Q16Codes::kWords;
    reinterpret_cast<uint2*>(g)[quarter] = make_uint2(h[0], h[1]), reinterpret_cast<uint2*>(g + 2)[quarter] = make_uint2(l[0], l[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = 2 * quarter + i;   // the word's place in its group
        int8_t* p = to.quarters + 2 * (row + s) + 4 * (16 * (w & 3) + 2 * (lane >> 2) + (w >> 2));
        *reinterpret_cast<uint32_t*>(p) = h[i], *reinterpret_cast<uint32_t*>(p + kSpan) = l[i];
    }
    if (quarter == 0) g[4] = make_uint4(__float_as_uint(d), static_cast<uint32_t>(sum), static_cast<uint32_t>(other), 0u), to.d[group] = d;
}

struct Call {
    cudaStream_t s;
    const uint8_t* w;
    int64_t row_bytes;
    int n_out, n_in;
    Q16Codes x;
    int rows;
    float* out;
    int64_t ld_out;
    int device;
    bool copies;   ///< the card can take the tensor cores' kernel
    int way;       ///< of q16_product_by
};

Q16Codes from_row(const Q16Codes& x, int64_t r, int n_in) {
    return {x.groups + r * (n_in / kGroup) * Q16Codes::kWords, x.quarters + 2 * r * n_in, x.d + r * (n_in / kGroup)};
}

template <QuantFormat F, int V>
int chains(const Call& c, const uint16_t* t, int at) {
    const int n = std::min(V, c.rows - at);
    row::q8_chain_launch<F, V>(c.s, c.copies, c.w, c.row_bytes, c.n_out, c.n_in, from_row(c.x, at, c.n_in), t, c.out + at * c.ld_out, c.ld_out, n);
    return at + n;
}

/// The rows from which the tensor cores beat one pass over the weights on RTX 30 cards: the grid types' decoding for them costs more.
template <QuantFormat F>
constexpr int kFewFrom = (F == QuantFormat::IQ1_S || F == QuantFormat::IQ1_M || F == QuantFormat::IQ2_XXS || F == QuantFormat::IQ2_XS ||
                           F == QuantFormat::IQ2_S || F == QuantFormat::IQ3_XXS || F == QuantFormat::IQ3_S) ? 5 : 3;

template <QuantFormat F>
bool pick(const Call& c) {
    const int few_from = c.way == 2 ? 1 : c.way == 0 || !c.copies ? 17 : kFewFrom<F>;
    const uint16_t* t = q8_table(F, c.device);
    if (t == nullptr) return false;
    for (int at = 0; at < c.rows;) {
        const int n = std::min(c.rows - at, 16);
        if (n >= few_from) {
            const dim3 blocks(static_cast<unsigned>((c.n_out + 15) / 16));
            const Q16Codes x = from_row(c.x, at, c.n_in);
            float* out = c.out + at * c.ld_out;
            if (n > 8) row::q8_few_kernel<F, 2, Q16Codes><<<blocks, 128, 0, c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in, x, t, out, c.ld_out, n);
            else row::q8_few_kernel<F, 1, Q16Codes><<<blocks, 128, 0, c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in, x, t, out, c.ld_out, n);
            at += n;
        } else if (n == 1) at = chains<F, 1>(c, t, at);
        else if (n == 2) at = chains<F, 2>(c, t, at);
        else at = chains<F, 4>(c, t, at);
    }
    return true;
}

}  // namespace

bool q16_rows_take(QuantFormat f, int64_t n_in) { return q8_rows_take(f, n_in); }

uint64_t q16_codes_bytes(int rows, int64_t n_in) {
    const auto groups = static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_in / kGroup);
    return groups * (16 * Q16Codes::kWords + 2 * kGroup + sizeof(float)) / 16 * 16 + 16;
}

Q16Codes q16_codes_at(void* p, int rows, int64_t n_in) {
    const int64_t groups = rows * (n_in / kGroup);
    const auto words = static_cast<uint4*>(p);
    const auto quarters = reinterpret_cast<int8_t*>(words + groups * Q16Codes::kWords);
    return {words, quarters, reinterpret_cast<float*>(quarters + 2 * kGroup * groups)};
}

cudaError_t q16_codes(cudaStream_t s, const float* x, int rows, int n_in, const Q16Codes& to) {
    q16_codes_kernel<<<dim3(static_cast<unsigned>((n_in / kSpan + kWarps - 1) / kWarps), static_cast<unsigned>(rows)), 32 * kWarps, 0, s>>>(x, n_in, to);
    return cudaGetLastError();
}

cudaError_t q16_product_by(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q16Codes& x, int rows, float* out, int64_t ld_out, int way) {
    int device = 0, major = 0;
    if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
    if (const cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device); e != cudaSuccess) return e;
    const bool copies = major >= 8;   // to shared memory without a register: the tensor cores' kernel needs it
    if (way == 2 && !copies) return cudaErrorNotSupported;
    if (reinterpret_cast<uintptr_t>(w) % q8_rows_align(f) != 0) return cudaErrorInvalidValue;
    const Call c{s, w, static_cast<int64_t>(n_in / backend::lowbit::block_elems(f)) * backend::lowbit::block_bytes(f), n_out, n_in, x, rows, out, ld_out, device,
                 copies, way};
    using enum QuantFormat;
    bool done = false;
    switch (f) {
        case IQ1_S: done = pick<IQ1_S>(c); break;
        case IQ1_M: done = pick<IQ1_M>(c); break;
        case IQ2_XXS: done = pick<IQ2_XXS>(c); break;
        case IQ2_XS: done = pick<IQ2_XS>(c); break;
        case IQ2_S: done = pick<IQ2_S>(c); break;
        case IQ3_XXS: done = pick<IQ3_XXS>(c); break;
        case IQ3_S: done = pick<IQ3_S>(c); break;
        case IQ4_XS: done = pick<IQ4_XS>(c); break;
        case IQ4_NL: done = pick<IQ4_NL>(c); break;
        case Q2_K: done = pick<Q2_K>(c); break;
        case Q3_K: done = pick<Q3_K>(c); break;
        case Q4_K: done = pick<Q4_K>(c); break;
        case Q5_K: done = pick<Q5_K>(c); break;
        case Q6_K: done = pick<Q6_K>(c); break;
        case Q8_0: done = pick<Q8_0>(c); break;
        default: break;
    }
    return done ? cudaGetLastError() : cudaErrorInvalidValue;
}

cudaError_t q16_product(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q16Codes& x, int rows, float* out, int64_t ld_out) {
    return q16_product_by(s, f, w, n_out, n_in, x, rows, out, ld_out, -1);
}

}  // namespace basalt::oldgpu
