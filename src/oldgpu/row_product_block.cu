// src/oldgpu/row_product_block.cu - row_product.hpp for the types that are read through shared memory (row_block.cuh).
#include "oldgpu/row_fp4.cuh"
#include "oldgpu/row_grid.cuh"
#include "oldgpu/row_product.hpp"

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
/// `One`: the weight rows a thread takes with a single activation row; with more it takes two, which share their reads.
/// Small blocks of threads, so that a matrix of few rows keeps every part of the card busy.
template <QuantFormat F, int One>
bool launch(const RowCall& c) {
    constexpr int T = 128;
    int at = launch_groups<F, 2, 4, T>(c, 0);
    at = launch_groups<F, 2, 3, T>(c, at);
    at = launch_groups<F, 2, 2, T>(c, at);
    launch_groups<F, One, 1, T>(c, at);
    return true;
}

}  // namespace

bool row_product_block(QuantFormat fmt, const RowCall& c) {
    using enum QuantFormat;
    switch (fmt) {
        case IQ1_S: return launch<IQ1_S, 2>(c);
        case IQ1_M: return launch<IQ1_M, 2>(c);
        case IQ2_XXS: return launch<IQ2_XXS, 1>(c);
        case IQ2_XS: return launch<IQ2_XS, 1>(c);
        case IQ2_S: return launch<IQ2_S, 1>(c);
        case IQ3_XXS: return launch<IQ3_XXS, 1>(c);
        case IQ3_S: return launch<IQ3_S, 1>(c);
        case NVFP4: return launch<NVFP4, 2>(c);
        default: return false;
    }
}

}  // namespace basalt::oldgpu
