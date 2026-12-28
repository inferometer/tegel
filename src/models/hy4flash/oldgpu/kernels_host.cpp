// src/models/hy4flash/oldgpu/kernels_host.cpp - the host parts of kernels.hpp: the Engram table's rows, and the references. No CUDA.
#include "models/hy4flash/oldgpu/kernels.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "basalt/backend/types.hpp"
#include "models/hy4flash/engram.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::models::hy4flash::oldgpu {
namespace {
constexpr int kE4m3Gguf = 43, kE4m3 = 44, kBf16 = 30, kIq4Nl = 20;
}

// a product, then a sum, as Basalt's loop rounds them: no fused multiply-add here
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
__attribute__((optimize("fp-contract=off")))
#endif
void engram_norm_row(const float* v, const float* norm_w, float valid, int n, float* out) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss = ss + v[i] * v[i];
    const float r = 1.0f / std::sqrt(ss / static_cast<float>(n) + 1.1920929e-07f);
    for (int i = 0; i < n; ++i) out[i] = ((v[i] * r) * norm_w[i]) * valid;
}

uint32_t engram_row_bytes(int type, int n) {
    if (n <= 0) return 0;
    if (type == kE4m3 || type == kE4m3Gguf) return static_cast<uint32_t>(n);
    if (type == kBf16) return static_cast<uint32_t>(2 * n);
    if (type == kIq4Nl && n % 32 == 0) return static_cast<uint32_t>(n / 32 * 18);
    return 0;
}

bool engram_row_values(int type, const uint8_t* row, int n, float* out) {
    if (engram_row_bytes(type, n) == 0) return false;
    if (type == kE4m3 || type == kE4m3Gguf) {
        for (int i = 0; i < n; ++i) out[i] = e4m3_to_f32(row[i]);
    } else if (type == kBf16) {
        for (int i = 0; i < n; ++i) {
            const uint32_t u = static_cast<uint32_t>(row[2 * i] | (row[2 * i + 1] << 8)) << 16;
            std::memcpy(out + i, &u, 4);
        }
    } else {
        for (int i = 0; i < n; ++i) out[i] = backend::lowbit::decode_elem(backend::QuantFormat::IQ4_NL, row + static_cast<size_t>(i / 32) * 18, i % 32);
    }
    return true;
}

void engram_apply_reference(const float* kv, const float* kv_b, const float* gate_w, const float* pre_gamma, const float* hc_scale, const float* valid, int rows,
                            int n, float eps, const float* x, double* out) {
    const size_t N = static_cast<size_t>(n);
    std::vector<double> key(N), val(N);
    for (int r = 0; r < rows; ++r) {
        const float* row = kv + static_cast<size_t>(r) * 5 * N;
        double ssv = 0.0;
        for (size_t j = 0; j < N; ++j) val[j] = static_cast<double>(row[4 * N + j]) + kv_b[4 * N + j], ssv += val[j] * val[j];
        const double rv = 1.0 / std::sqrt(ssv / n + static_cast<double>(eps));
        for (int i = 0; i < 4; ++i) {
            const float* xi = x + (static_cast<size_t>(r) * 4 + i) * N;
            double ssx = 0.0, ssk = 0.0, dot = 0.0;
            for (size_t j = 0; j < N; ++j) {
                key[j] = static_cast<double>(row[i * N + j]) + kv_b[i * N + j];
                ssx += static_cast<double>(xi[j]) * xi[j], ssk += key[j] * key[j];
            }
            const double rx = 1.0 / std::sqrt(ssx / n + static_cast<double>(eps)), rk = 1.0 / std::sqrt(ssk / n + static_cast<double>(eps));
            for (size_t j = 0; j < N; ++j) dot += xi[j] * rx * key[j] * rk * gate_w[i * N + j];
            dot /= std::sqrt(static_cast<double>(n));
            const double mag = std::sqrt(std::max(std::abs(dot), 1e-6)), gate = 1.0 / (1.0 + std::exp(dot < 0.0 ? mag : -mag));
            for (size_t j = 0; j < N; ++j)
                out[(static_cast<size_t>(r) * 4 + i) * N + j] = xi[j] + val[j] * rv * pre_gamma[j] * (gate + hc_scale[i * N + j]) * valid[r];
        }
    }
}

}  // namespace basalt::models::hy4flash::oldgpu
