// src/oldgpu/row_product_block.cu - row_product.hpp for the types that are read through shared memory (row_block.cuh).
#include "oldgpu/row_fp4.cuh"
#include "oldgpu/row_grid.cuh"
#include "oldgpu/row_product.hpp"
#include "oldgpu/row_spans_fp.cuh"
#include "oldgpu/row_window.cuh"

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;

/// The groups of V rows from row `from` on; returns the first row not taken.
template <QuantFormat F, int M, int V, int T>
int launch_groups(const RowCall& c, int from) {
    const int groups = (c.rows - from) / V;
    if (groups <= 0) return from;
    constexpr int kRows = T / 4 * M;
    row::block_kernel<F, M, V, T><<<dim3(static_cast<unsigned>((c.n_out + kRows - 1) / kRows), static_cast<unsigned>(groups)), T, 0, c.stream>>>(
        c.w, c.row_bytes, c.n_out, c.n_in, c.x + static_cast<int64_t>(from) * c.n_in, c.out + from * c.ld_out, c.ld_out);
    return from + groups * V;
}

/// Whether the current device is of sm_80 or later.
bool ampere() {
    int device = 0, major = 0;
    return cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 8;
}

/// Windows by eights, the rest by fours and less.  Two weight rows a thread share its reads of the activations.  With a
/// single row of activations that pays on the older cards only, and only in a matrix of enough rows to keep all threads busy.
template <QuantFormat F>
bool launch(const RowCall& c) {
    constexpr int T = 128;   // small blocks, so that a matrix of few rows spreads over the card
    int at = row::launch_window<F, 3, 8, 128>(c);
    at = launch_groups<F, 2, 4, T>(c, at);
    at = launch_groups<F, 2, 3, T>(c, at);
    at = launch_groups<F, 2, 2, T>(c, at);
    if (c.n_out >= 4096 && !ampere()) at = launch_groups<F, 2, 1, T>(c, at);
    launch_groups<F, 1, 1, T>(c, at);
    return true;
}

}  // namespace

bool row_product_block(QuantFormat fmt, const RowCall& c) {
    using enum QuantFormat;
    switch (fmt) {
        case IQ1_S: return launch<IQ1_S>(c);
        case IQ1_M: return launch<IQ1_M>(c);
        case IQ2_XXS: return launch<IQ2_XXS>(c);
        case IQ2_XS: return launch<IQ2_XS>(c);
        case IQ2_S: return launch<IQ2_S>(c);
        case IQ3_XXS: return launch<IQ3_XXS>(c);
        case IQ3_S: return launch<IQ3_S>(c);
        case NVFP4: return launch<NVFP4>(c);
        case MXFP4: return launch<MXFP4>(c);
        default: return false;
    }
}

}  // namespace basalt::oldgpu
