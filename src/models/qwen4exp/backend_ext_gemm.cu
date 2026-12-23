// src/models/qwen4exp/backend_ext_gemm.cu - portable batched matrix product over packed weight rows.
//
// One warp owns one output row.  Lane l reads elements l, l+32, ...: 32 neighbours share a sub-block, so a lane reads a
// block's header once and then only its own codes.  A weight is decoded once and applied to a group of tokens.  The
// lane order, the reduction order and each weight's rounding are those of backend/common/expert_math.hpp.  Plain sm_60+
// CUDA.
#include "models/qwen4exp/backend_ext_gemm.hpp"

#include <limits>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using backend::QuantFormat;
using backend::Result;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kGroup = 8;  ///< tokens served by one weight decode

__device__ __forceinline__ uint32_t rd16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(static_cast<uint16_t>(rd16(p)))); }

/// The 6-bit scale and minimum of sub-block j of a Q4_K / Q5_K header (12 bytes at `q`).
__device__ __forceinline__ void k_scale_min(const uint32_t (&q)[3], int j, float d, float m, float& scale, float& minv) {
    const int s4 = 8 * (j & 3);
    uint32_t sc, mn;
    if (j < 4) {
        sc = (q[0] >> s4) & 63u;
        mn = (q[1] >> s4) & 63u;
    } else {
        sc = ((q[2] >> s4) & 15u) | (((q[0] >> (s4 + 6)) & 3u) << 4);
        mn = ((q[2] >> (s4 + 4)) & 15u) | (((q[1] >> (s4 + 6)) & 3u) << 4);
    }
    scale = d * static_cast<float>(sc);
    minv = m * static_cast<float>(mn);
}
__device__ __forceinline__ void k_header(const uint8_t* blk, float& d, float& m, uint32_t (&q)[3]) {
    d = half_at(blk);
    m = half_at(blk + 2);
#pragma unroll
    for (int i = 0; i < 3; ++i) q[i] = rd16(blk + 4 + 4 * i) | (rd16(blk + 6 + 4 * i) << 16);
}

/// f(k, weight) for this lane's elements of one row, k ascending.
template <QuantFormat F, typename Fn>
__device__ __forceinline__ void for_lane(const uint8_t* row, int cols, int lane, Fn f) {
    if constexpr (F == QuantFormat::F32) {
        for (int k = lane; k < cols; k += 32) f(k, reinterpret_cast<const float*>(row)[k]);
    } else if constexpr (F == QuantFormat::BF16) {
        for (int k = lane; k < cols; k += 32) f(k, __uint_as_float(rd16(row + 2 * k) << 16));
    } else if constexpr (F == QuantFormat::F16) {
        for (int k = lane; k < cols; k += 32) f(k, half_at(row + 2 * k));
    } else if constexpr (F == QuantFormat::Q8_0) {
        for (int k = lane; k < cols; k += 32, row += 34)
            f(k, static_cast<float>(static_cast<int8_t>(row[2 + lane])) * half_at(row));
    } else if constexpr (F == QuantFormat::Q4_K || F == QuantFormat::Q5_K) {
        constexpr bool five = F == QuantFormat::Q5_K;
        for (int base = 0; base < cols; base += 256, row += five ? 176 : 144) {
            float d, m;
            uint32_t q[3];
            k_header(row, d, m, q);
            const uint32_t high = five ? row[16 + lane] : 0u;
            const uint8_t* codes = row + (five ? 48 : 16) + lane;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t b = codes[32 * g];
                float scale, minv;
                k_scale_min(q, 2 * g, d, m, scale, minv);
                f(base + 64 * g + lane, fmaf(scale, static_cast<float>((b & 15u) | (((high >> (2 * g)) & 1u) << 4)), -minv));
                k_scale_min(q, 2 * g + 1, d, m, scale, minv);
                f(base + 64 * g + 32 + lane,
                  fmaf(scale, static_cast<float>((b >> 4) | (((high >> (2 * g + 1)) & 1u) << 4)), -minv));
            }
        }
    } else if constexpr (F == QuantFormat::Q6_K) {
        for (int base = 0; base < cols; base += 256, row += 210) {
            const float d = half_at(row + 208);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t b0 = row[64 * h + lane], b1 = row[64 * h + 32 + lane], top = row[128 + 32 * h + lane];
                const int8_t* sc = reinterpret_cast<const int8_t*>(row + 192 + 8 * h + (lane >> 4));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t b = (g & 1) ? b1 : b0;
                    const int code = static_cast<int>(((g < 2 ? b : b >> 4) & 15u) | (((top >> (2 * g)) & 3u) << 4)) - 32;
                    f(base + 128 * h + 32 * g + lane, d * static_cast<float>(sc[2 * g]) * static_cast<float>(code));
                }
            }
        }
    } else if constexpr (F == QuantFormat::IQ4_XS) {
        const int at = 8 + (lane & 15), shift = lane < 16 ? 0 : 4;
        for (int base = 0; base < cols; base += 256, row += 136) {
            const float d = half_at(row);
            const uint32_t hi = rd16(row + 2), lo = rd16(row + 4) | (rd16(row + 6) << 16);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int ls = static_cast<int>(((lo >> (4 * g)) & 15u) | (((hi >> (2 * g)) & 3u) << 4)) - 32;
                f(base + 32 * g + lane, d * static_cast<float>(ls) *
                                            backend::lowbit::iq4nl_value(static_cast<uint8_t>((row[at + 16 * g] >> shift) & 15u)));
            }
        }
    } else {
        constexpr int elems = static_cast<int>(math::block_elems(F));
        constexpr int bytes = static_cast<int>(math::block_bytes(F));
        for (int k = lane; k < cols; k += 32) {
            const unsigned uk = static_cast<unsigned>(k);
            f(k, backend::lowbit::decode_elem(F, row + (uk / elems) * bytes, static_cast<int>(uk % elems)));
        }
    }
}

/// Lanes added at distance 16, 8, 4, 2, 1; the sum is lane 0's.
__device__ __forceinline__ float lane_sum(float a) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
    return a;
}

template <QuantFormat F, int J>
__global__ void gemm_kernel(const uint8_t* w, int64_t row_bytes, int cols, int64_t out_rows, const float* x,
                            float* out) {
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (o >= out_rows) return;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * J;
    const float* xt = x + t0 * cols;
    float acc[J];
#pragma unroll
    for (int j = 0; j < J; ++j) acc[j] = 0.0f;
    for_lane<F>(w + o * row_bytes, cols, lane, [&](int k, float v) {
#pragma unroll
        for (int j = 0; j < J; ++j) acc[j] = fmaf(v, xt[static_cast<int64_t>(j) * cols + k], acc[j]);
    });
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float a = lane_sum(acc[j]);
        if (lane == 0) out[(t0 + j) * out_rows + o] = a;
    }
}

/// J neighbouring items share a blob.
template <QuantFormat F, int J>
__global__ void gemm_items_kernel(const ExpertItem* items, int64_t offset, int64_t row_bytes, int cols, int64_t out_rows,
                                  const float* x, bool by_row, float* out) {
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (o >= out_rows) return;
    const int64_t i = static_cast<int64_t>(blockIdx.y) * J;
    const float* xt[J];
    float acc[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        xt[j] = x + (by_row ? items[i + j].row : i + j) * cols;
        acc[j] = 0.0f;
    }
    for_lane<F>(items[i].blob + offset + o * row_bytes, cols, lane, [&](int k, float v) {
#pragma unroll
        for (int j = 0; j < J; ++j) acc[j] = fmaf(v, xt[j][k], acc[j]);
    });
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float a = lane_sum(acc[j]);
        if (lane == 0) out[(i + j) * out_rows + o] = a;
    }
}

template <QuantFormat F>
Result launch(cudaStream_t s, const detail::MatView& w, const float* x, float* out, int64_t rows, const char* what) {
    const int64_t bx = (w.rows + kWarps - 1) / kWarps;
    constexpr int64_t kMaxY = 65535;
    const int cols = static_cast<int>(w.cols);
    int64_t t = 0;
    while (rows - t >= kGroup) {
        int64_t groups = (rows - t) / kGroup;
        if (groups > kMaxY) groups = kMaxY;
        gemm_kernel<F, kGroup><<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(groups)), kThreads, 0, s>>>(
            w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
        t += groups * kGroup;
    }
    if (t < rows)
        gemm_kernel<F, 1><<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(rows - t)), kThreads, 0, s>>>(
            w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return backend::error(std::string("qwen4exp extension: ") + what + ": " + cudaGetErrorString(e));
}

template <QuantFormat F, int J>
void launch_runs(cudaStream_t s, const ItemMatrix& m, const ExpertItem* items, int64_t from, int64_t n, const float* x,
                 bool by_row, float* out) {
    if (n <= 0) return;
    const unsigned bx = static_cast<unsigned>((m.rows + kWarps - 1) / kWarps);
    gemm_items_kernel<F, J><<<dim3(bx, static_cast<unsigned>(n / J)), kThreads, 0, s>>>(
        items + from, m.offset, math::row_bytes(F, m.cols), static_cast<int>(m.cols), m.rows,
        by_row ? x : x + from * m.cols, by_row, out + from * m.rows);
}

template <QuantFormat F>
Result launch_items(cudaStream_t s, const ItemMatrix& m, const ExpertItem* items, int64_t n, const int (&in_runs)[3],
                    const float* x, bool by_row, float* out, const char* what) {
    const int64_t a = in_runs[0], b = a + in_runs[1], c = b + in_runs[2];
    launch_runs<F, 8>(s, m, items, 0, a, x, by_row, out);
    launch_runs<F, 4>(s, m, items, a, b - a, x, by_row, out);
    launch_runs<F, 2>(s, m, items, b, c - b, x, by_row, out);
    launch_runs<F, 1>(s, m, items, c, n - c, x, by_row, out);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return backend::error(std::string("qwen4exp extension: ") + what + ": " + cudaGetErrorString(e));
}

/// run.operator()<F>() for the format, or a refusal.
template <typename Run>
Result for_format(QuantFormat fmt, const char* what, Run run) {
    switch (fmt) {
#define Q4_FORMAT_CASE(F) \
    case QuantFormat::F: return run.template operator()<QuantFormat::F>();
        Q4_FORMAT_CASE(F32)
        Q4_FORMAT_CASE(F16)
        Q4_FORMAT_CASE(BF16)
        Q4_FORMAT_CASE(Q8_0)
        Q4_FORMAT_CASE(Q4_K)
        Q4_FORMAT_CASE(Q5_K)
        Q4_FORMAT_CASE(Q6_K)
        Q4_FORMAT_CASE(IQ2_XXS)
        Q4_FORMAT_CASE(IQ2_XS)
        Q4_FORMAT_CASE(IQ2_S)
        Q4_FORMAT_CASE(IQ3_XXS)
        Q4_FORMAT_CASE(IQ3_S)
        Q4_FORMAT_CASE(IQ4_NL)
        Q4_FORMAT_CASE(IQ4_XS)
        Q4_FORMAT_CASE(Q2_0)
#undef Q4_FORMAT_CASE
        default: return backend::error(std::string("qwen4exp extension: ") + what + ": unsupported weight format");
    }
}

}  // namespace

Result gemm(cudaStream_t s, const detail::MatView& w, const float* x, float* out, int64_t rows, const char* what) {
    const auto bad = [&](const char* why) {
        return backend::error(std::string("qwen4exp extension: ") + what + ": " + why);
    };
    if (rows <= 0) return {};
    if (w.cols > std::numeric_limits<int>::max() || w.rows > std::numeric_limits<int>::max())
        return bad("matrix exceeds the kernel's index range");
    const uintptr_t align = w.fmt == QuantFormat::F32 ? 4 : 2;
    if (reinterpret_cast<uintptr_t>(w.data) % align != 0 || static_cast<uintptr_t>(w.row_bytes) % align != 0)
        return bad("weight rows are not aligned");
    return for_format(w.fmt, what, [&]<QuantFormat F>() { return launch<F>(s, w, x, out, rows, what); });
}

Result gemm_items(cudaStream_t s, const ItemMatrix& m, const ExpertItem* items, int64_t n, const int (&in_runs)[3],
                  const float* x, bool by_row, float* out, const char* what) {
    if (n <= 0) return {};
    if (in_runs[0] % 8 != 0 || in_runs[1] % 4 != 0 || in_runs[2] % 2 != 0 || in_runs[0] < 0 || in_runs[1] < 0 ||
        in_runs[2] < 0 || static_cast<int64_t>(in_runs[0]) + in_runs[1] + in_runs[2] > n)
        return backend::error(std::string("qwen4exp extension: ") + what + ": invalid runs");
    if (n > 65535 || m.rows <= 0 || m.cols <= 0 || m.cols % math::block_elems(m.fmt) != 0 || m.offset % 4 != 0)
        return backend::error(std::string("qwen4exp extension: ") + what + ": invalid item matrix");
    return for_format(m.fmt, what,
                      [&]<QuantFormat F>() { return launch_items<F>(s, m, items, n, in_runs, x, by_row, out, what); });
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
