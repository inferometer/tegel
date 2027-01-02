// src/oldgpu/q8_rows.cu - see q8_rows.hpp.
#include "oldgpu/q8_rows.hpp"

#include "basalt/kernels/q8_1_finite.hpp"
#include "oldgpu/q8_block.cuh"
#include "oldgpu/q8_fp4.cuh"

#include <algorithm>
#include <mutex>

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;

constexpr int kSpan = row::kSpan, kGroup = row::kGroup, kWarps = 4;

/// A warp rounds a span of a row: a thread 8 values, four threads a group.
__global__ void q8_codes_kernel(const float* __restrict__ x, int n_in, Q8Codes to) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * n_in;
    const int s = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kSpan, lane = threadIdx.x & 31;
    if (s >= n_in) return;
    const float4 a = reinterpret_cast<const float4*>(x + row + s)[2 * lane], b = reinterpret_cast<const float4*>(x + row + s)[2 * lane + 1];
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t bits = 0;   // infinity and NaN are the largest: the group's scale, and with it the row's products, is then no number either
#pragma unroll
    for (int i = 0; i < 8; ++i) bits = max(bits, kernels::magnitude_bits(v[i]));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 1)), bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 2));
    const float most = __uint_as_float(bits);
    const float to_code = most > 0.0f ? 127.0f / most : 0.0f;
    uint32_t c[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i >> 2] |= (static_cast<uint32_t>(static_cast<int>(rintf(v[i] * to_code))) & 255u) << (8 * (i & 3));
    *reinterpret_cast<uint2*>(to.codes + row + s + 8 * lane) = make_uint2(c[0], c[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = 2 * (lane & 3) + i;   // the word's place in its group
        *reinterpret_cast<uint32_t*>(to.quarters + row + s + 4 * (16 * (w & 3) + 2 * (lane >> 2) + (w >> 2))) = c[i];
    }
    if ((lane & 3) == 0) to.d[(row + s) / kGroup + (lane >> 2)] = most / 127.0f;
}

struct Call {
    cudaStream_t s;
    const uint8_t* w;
    int64_t row_bytes;
    int n_out, n_in;
    Q8Codes x;
    int rows;
    float* out;
    int64_t ld_out;
    int device;
    bool tile;   ///< windows of kTileFrom<F> rows and more on the int8 tensor cores
    bool few;    ///< windows of few_from<F>() rows and more by q8_few_kernel
    bool rtx30;  ///< such a card, whichever way was asked for
};

/// The window from which the tile is the faster way on RTX 20 cards, measured on an RTX 2070 at 17,408 x 5,120 and 12,288 x 2,048 (docs/oldgpu/TECHNIQUES.md, 40).
template <QuantFormat F>
constexpr int kTileFrom = F == QuantFormat::Q4_K || F == QuantFormat::Q5_K ? 9 : 8;
/// The window from which q8_few_kernel is the faster way for a type and a shape, measured on an RTX A4000 (docs/oldgpu/TECHNIQUES.md,
/// 41). Q8_0's chains decode nothing and NVFP4's little (they read a row as fast as the card reads memory), so both hold out to 4
/// rows on every shape; the kernel's IQ1 decoding costs three chains of one row, so those
/// types take it only where two launches of chains would be needed anyway; the other grid types gain at 3 rows only where the
/// matrix has at least twice as many rows as columns, and with long rows the chains hold out to 4.
template <QuantFormat F>
constexpr int few_from(int n_out, int n_in) {
    using Q = QuantFormat;
    if (F == Q::IQ1_S || F == Q::IQ1_M) return 11;   // calculated from the times at 8 and 16 rows; no window of 9 to 12 rows is measured
    if (F == Q::Q8_0 || F == Q::NVFP4) return 5;
    if (F == Q::Q2_K || F == Q::Q3_K || F == Q::Q5_K || F == Q::Q6_K || n_out >= 2 * n_in) return 3;
    return F == Q::Q4_K ? 4 : 5;
}

/// A type's table on a card, made at its first product there and kept; the types that read their grids in place have none.
template <QuantFormat F>
const uint16_t* table(int device) {
    static std::mutex lock;
    static uint16_t* made[16] = {};
    if constexpr (!row::Q8Span<F>::kTable) return reinterpret_cast<const uint16_t*>(&lock);   // never read
    else {
        const std::lock_guard<std::mutex> hold(lock);
        if (device < 0 || device >= 16) return nullptr;
        if (made[device] == nullptr) {
            constexpr int n = row::Packed<F>::kEntries;
            void* p = nullptr;
            if (cudaMalloc(&p, static_cast<size_t>(n) * sizeof(uint16_t)) != cudaSuccess) return nullptr;
            row::q8_table_kernel<F><<<(n + 255) / 256, 256>>>(static_cast<uint16_t*>(p));
            if (cudaDeviceSynchronize() != cudaSuccess) return cudaFree(p), nullptr;
            made[device] = static_cast<uint16_t*>(p);
        }
        return made[device];
    }
}

/// The rows from `at` on, at most V of them in one pass over the weights; returns the first row not taken.
template <QuantFormat F, int V>
int chains(const Call& c, const uint16_t* t, int at) {
    const int n = std::min(V, c.rows - at);
    const Q8Codes x{c.x.codes + static_cast<int64_t>(at) * c.n_in, c.x.d + static_cast<int64_t>(at) * (c.n_in / kGroup), nullptr};
    row::q8_chain_launch<F, V>(c.s, c.rtx30, c.w, c.row_bytes, c.n_out, c.n_in, x, t, c.out + at * c.ld_out, c.ld_out, n);
    return at + n;
}

template <QuantFormat F>
bool pick(const Call& c) {
    const uint16_t* t = table<F>(c.device);
    if (t == nullptr) return false;
    static_assert(row::kQ8FewRows == row::kQ8TileRows);
    for (int at = 0; at < c.rows;) {
        const int n = std::min(c.rows - at, row::kQ8TileRows);
        const Q8Codes x{c.x.codes + static_cast<int64_t>(at) * c.n_in, c.x.d + static_cast<int64_t>(at) * (c.n_in / kGroup), c.x.quarters + static_cast<int64_t>(at) * c.n_in};
        if (c.few && n >= few_from<F>(c.n_out, c.n_in)) {
            const dim3 blocks(static_cast<unsigned>((c.n_out + 15) / 16));
            if (n > 8) row::q8_few_kernel<F, 2, Q8Codes><<<blocks, 128, 0, c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in, x, t, c.out + at * c.ld_out, c.ld_out, n);
            else row::q8_few_kernel<F, 1, Q8Codes><<<blocks, 128, 0, c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in, x, t, c.out + at * c.ld_out, c.ld_out, n);
            at += n;
            continue;
        }
        if (c.tile && !c.few && n >= kTileFrom<F>) {   // with the few-row kernel on the card, what it leaves is the chains'
            row::q8_tile_kernel<F><<<dim3(static_cast<unsigned>((c.n_out + 31) / 32)), 128, 0, c.s>>>(c.w, c.row_bytes, c.n_out, c.n_in, x, t, c.out + at * c.ld_out, c.ld_out, n);
            at += n;
            continue;
        }
        switch (c.rows - at) {
            case 1: at = chains<F, 1>(c, t, at); break;
            case 2: at = chains<F, 2>(c, t, at); break;
            case 3: at = chains<F, 3>(c, t, at); break;
            case 4: at = chains<F, 4>(c, t, at); break;
            case 5: at = chains<F, 5>(c, t, at); break;
            case 6: at = chains<F, 6>(c, t, at); break;
            case 7: at = chains<F, 7>(c, t, at); break;
            default: at = chains<F, 8>(c, t, at); break;
        }
    }
    return true;
}

bool dispatch(QuantFormat f, const Call& c) {
    using enum QuantFormat;
    switch (f) {
        case IQ1_S: return pick<IQ1_S>(c);
        case IQ1_M: return pick<IQ1_M>(c);
        case IQ2_XXS: return pick<IQ2_XXS>(c);
        case IQ2_XS: return pick<IQ2_XS>(c);
        case IQ2_S: return pick<IQ2_S>(c);
        case IQ3_XXS: return pick<IQ3_XXS>(c);
        case IQ3_S: return pick<IQ3_S>(c);
        case IQ4_XS: return pick<IQ4_XS>(c);
        case IQ4_NL: return pick<IQ4_NL>(c);
        case Q2_K: return pick<Q2_K>(c);
        case Q3_K: return pick<Q3_K>(c);
        case Q4_K: return pick<Q4_K>(c);
        case Q5_K: return pick<Q5_K>(c);
        case Q6_K: return pick<Q6_K>(c);
        case Q8_0: return pick<Q8_0>(c);
        case NVFP4: return pick<NVFP4>(c);
        default: return false;
    }
}

}  // namespace

const uint16_t* q8_table(QuantFormat f, int device) {
    return f == QuantFormat::IQ1_S ? table<QuantFormat::IQ1_S>(device) : f == QuantFormat::IQ1_M ? table<QuantFormat::IQ1_M>(device) : table<QuantFormat::Q8_0>(device);
}

bool q8_rows_take(QuantFormat f, int64_t n_in) {
    using enum QuantFormat;
    if (n_in <= 0 || n_in % kSpan != 0) return false;
    switch (f) {
        case IQ1_S: case IQ1_M: case IQ2_XXS: case IQ2_XS: case IQ2_S: case IQ3_XXS: case IQ3_S: case IQ4_XS: case IQ4_NL:
        case Q2_K: case Q3_K: case Q4_K: case Q5_K: case Q6_K: case Q8_0: case NVFP4: return true;
        default: return false;
    }
}

uint64_t q8_codes_bytes(int rows, int64_t n_in) { return static_cast<uint64_t>(rows) * static_cast<uint64_t>(2 * n_in + n_in / 8); }

Q8Codes q8_codes_at(void* p, int rows, int64_t n_in) {
    const auto codes = static_cast<int8_t*>(p);
    return {codes, reinterpret_cast<float*>(codes + 2 * static_cast<int64_t>(rows) * n_in), codes + static_cast<int64_t>(rows) * n_in};
}

cudaError_t q8_codes(cudaStream_t s, const float* x, int rows, int n_in, const Q8Codes& to) {
    q8_codes_kernel<<<dim3(static_cast<unsigned>((n_in / kSpan + kWarps - 1) / kWarps), static_cast<unsigned>(rows)), 32 * kWarps, 0, s>>>(x, n_in, to);
    return cudaGetLastError();
}

cudaError_t q8_product_by(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q8Codes& x, int rows, float* out, int64_t ld_out, int tile) {
    int device = 0, major = 0, minor = 0;
    if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
    if (const cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device); e != cudaSuccess) return e;
    if (const cudaError_t e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device); e != cudaSuccess) return e;
    const bool cores = 10 * major + minor >= 75, copies = major >= 8;   // int8 tensor cores; copies to shared memory without a register
    if ((tile == 1 && !cores) || (tile == 2 && !copies)) return cudaErrorNotSupported;
    if (reinterpret_cast<uintptr_t>(w) % q8_rows_align(f) != 0) return cudaErrorInvalidValue;
    const Call c{s, w, static_cast<int64_t>(n_in / backend::lowbit::block_elems(f)) * backend::lowbit::block_bytes(f), n_out, n_in, x, rows, out, ld_out, device,
                 tile == 1 || (tile < 0 && cores), tile == 2 || (tile < 0 && copies), copies};
    return dispatch(f, c) ? cudaGetLastError() : cudaErrorInvalidValue;
}

cudaError_t q8_product(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q8Codes& x, int rows, float* out, int64_t ld_out) {
    return q8_product_by(s, f, w, n_out, n_in, x, rows, out, ld_out, -1);
}

}  // namespace basalt::oldgpu
