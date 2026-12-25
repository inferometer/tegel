// src/oldgpu/row_product_iq.cu - row_product.hpp for the types with codebooks, and Q2_0.
#include "backend/common/lowbit_decode.hpp"
#include "oldgpu/row_product.cuh"

namespace basalt::oldgpu {
namespace row {

/// The IQ1 types through the plain decoder.
template <QuantFormat F, int G>
struct SpanPlain {
    static constexpr int kElems = backend::lowbit::block_elems(F), kBlockBytes = backend::lowbit::block_bytes(F);
    static constexpr int kBytes = 32 * G / kElems * kBlockBytes;
    const uint8_t* p;
    int first;
    ROW_FN void read(const uint8_t* at, int t) { p = at, first = 4 * t; }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int k = 32 * g + first;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = backend::lowbit::decode_elem(F, p + k / kElems * kBlockBytes, k % kElems + i);
    }
};
template <> struct Span<QuantFormat::IQ1_S, 8> : SpanPlain<QuantFormat::IQ1_S, 8> {};
template <> struct Span<QuantFormat::IQ1_M, 8> : SpanPlain<QuantFormat::IQ1_M, 8> {};

}  // namespace row

bool row_product_iq(backend::QuantFormat fmt, const RowCall& c) {
    using enum backend::QuantFormat;
    switch (fmt) {
        case Q2_0: row::launch_rows<Q2_0, 1, 2>(c); return true;
        case IQ1_S: row::launch_rows<IQ1_S, 1, 2>(c); return true;
        case IQ1_M: row::launch_rows<IQ1_M, 1, 2>(c); return true;
        case IQ2_XXS: row::launch_rows<IQ2_XXS, 1, 2>(c); return true;
        case IQ2_XS: row::launch_rows<IQ2_XS, 1, 2>(c); return true;
        case IQ2_S: row::launch_rows<IQ2_S, 1, 2>(c); return true;
        case IQ3_XXS: row::launch_rows<IQ3_XXS, 1, 2>(c); return true;
        case IQ3_S: row::launch_rows<IQ3_S, 1, 2>(c); return true;
        case IQ4_NL: row::launch_rows<IQ4_NL, 1, 2>(c); return true;
        case IQ4_XS: row::launch_rows<IQ4_XS, 1, 2>(c); return true;
        default: return false;
    }
}

}  // namespace basalt::oldgpu
