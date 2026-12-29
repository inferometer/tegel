// src/oldgpu/row_product.cpp - see row_product.hpp.
#include "oldgpu/row_product.hpp"

#include "backend/common/lowbit_geometry.hpp"

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;
namespace lowbit = backend::lowbit;

bool known(QuantFormat f) {
    switch (f) {
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q8_0:
        case QuantFormat::Q2_0:
        case QuantFormat::NVFP4:
        case QuantFormat::MXFP4:
        case QuantFormat::MXFP8:
        case QuantFormat::IQ1_S:
        case QuantFormat::IQ1_M:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS: return true;
        default: return false;
    }
}

}  // namespace

bool row_product_takes(QuantFormat fmt, int64_t n_in) {
    return known(fmt) && n_in > 0 && n_in % 32 == 0 && n_in % lowbit::block_elems(fmt) == 0;
}

bool row_product(cudaStream_t s, QuantFormat fmt, const uint8_t* w, int n_out, int n_in, const float* x, float* out,
                 int64_t ld_out, int rows, std::string& err, float by) {
    if (!row_product_takes(fmt, n_in)) {
        err = std::string("row_product: no kernel for rows of ") + std::to_string(n_in) + " values in " + quant_format_name(fmt);
        return false;
    }
    if (by != 1.0f && !row_product_scales(fmt)) return err = std::string("row_product: no scale at the store for ") + quant_format_name(fmt), false;
    if (rows <= 0 || n_out <= 0) return true;
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return err = "row_product: no current card", false;
    const RowCall c{s, w, static_cast<int64_t>(n_in / lowbit::block_elems(fmt)) * lowbit::block_bytes(fmt), n_out, n_in, x, out, ld_out, rows, 100 * major + 10 * minor, by};
    const bool launched = row_product_k(fmt, c) || row_product_iq(fmt, c) || row_product_block(fmt, c) || row_product_fp(fmt, c);
    const cudaError_t e = cudaGetLastError();
    if (launched && e == cudaSuccess) return true;
    err = std::string("row_product: ") + (launched ? cudaGetErrorString(e) : "a type without a family");
    return false;
}

}  // namespace basalt::oldgpu
