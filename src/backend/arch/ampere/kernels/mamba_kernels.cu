// src/backend/arch/ampere/kernels/mamba_kernels.cu - portable FP32 Mamba-2 mixer (conv1d + selective scan + gated
// grouped RMSNorm + out projection) for the ampere backend.
//
// Math follows Nemotron-H / llama.cpp mamba-base and the HF NemotronH Mamba-2 block:
//   in_proj = ssm_in @ x  ->  z | xBC | dt with widths [inner, conv_dim, n_head]
//   xBC = silu( conv1d(xBC_raw, depthwise K taps, causal) + conv_bias )  (state keeps last K-1 raw rows)
//   B/C split xBC into x [inner] | B [G*N] | C [G*N]; group of head h is g = h / (H/G)
//   dt = softplus(dt_raw + dt_bias[h])   -- NO lower clamp (dt < 0.001 / 1e-6 preserved)
//   dA = exp(dt * ssm_a[h]) with ssm_a = raw GGUF ssm_a = A = -exp(A_log)
//   state[h,p,n] = state*dA + (dt * x[p]) * B[g,n];  y[h,p] = sum_n state[h,p,n] * C[g,n] + ssm_d[h] * x[p]
//   gated group RMSNorm per row/group: v = y * silu(z); out = v * rsqrt(mean(v^2) + eps) * ssm_norm[c]
//   out = ssm_out @ out_norm
// State region layout: (conv_width-1)*conv_dim FP32 conv history rows (oldest first) then
// n_head*head_dim*state_size FP32 scan state [head][p][n]. All kernels are plain CUDA, sm_60+ compatible.
#include "../ampere.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::ampere {
namespace {

__device__ __forceinline__ float mamba_conv_weight(const uint8_t* row, QuantFormat fmt, int k, int block_elems,
                                                   int block_bytes) {
    const int64_t blk = k / block_elems;
    const int off = k % block_elems;
    return amp_decode_elem(fmt, row + blk * block_bytes, off);
}

struct MambaConvDev {
    const float* in_proj;      // [rows][in_proj_width]
    const uint8_t* conv_w;     // [conv_dim][conv_row_bytes]
    QuantFormat conv_fmt;
    int64_t conv_row_bytes;
    int conv_block_elems;
    int conv_block_bytes;
    const float* conv_bias;    // optional [conv_dim]
    float* xbc_out;            // [rows][conv_dim] conv+silu output
    float* conv_state;         // [conv_width-1][conv_dim] oldest first
    int rows;
    int in_proj_width;
    int inner;
    int conv_dim;
    int conv_width;
};

__global__ void __launch_bounds__(256) mamba_conv_silu_kernel(MambaConvDev d) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= d.conv_dim) return;
    const int K = d.conv_width;
    const uint8_t* row = d.conv_w + static_cast<int64_t>(c) * d.conv_row_bytes;
    float w[8];
    for (int k = 0; k < K; ++k) {
        w[k] = mamba_conv_weight(row, d.conv_fmt, k, d.conv_block_elems, d.conv_block_bytes);
    }
    float hist[8];
    for (int k = 0; k < K - 1; ++k) hist[k] = d.conv_state[static_cast<int64_t>(k) * d.conv_dim + c];
    const float bias = d.conv_bias != nullptr ? d.conv_bias[c] : 0.0f;
    for (int t = 0; t < d.rows; ++t) {
        const float raw = d.in_proj[static_cast<int64_t>(t) * d.in_proj_width + d.inner + c];
        float acc = bias;
        for (int k = 0; k < K - 1; ++k) acc = fmaf(w[k], hist[k], acc);
        acc = fmaf(w[K - 1], raw, acc);
        for (int k = 0; k + 1 < K - 1; ++k) hist[k] = hist[k + 1];
        if (K > 1) hist[K - 2] = raw;
        d.xbc_out[static_cast<int64_t>(t) * d.conv_dim + c] = amp_silu(acc);
    }
    for (int k = 0; k < K - 1; ++k) d.conv_state[static_cast<int64_t>(k) * d.conv_dim + c] = hist[k];
}

struct MambaScanDev {
    const float* xbc;          // [rows][conv_dim]
    const float* in_proj;      // [rows][in_proj_width] dt raw lives at dt_offset + h
    const float* ssm_a;        // [n_head]
    const float* ssm_d;        // [n_head]
    const float* dt_bias;      // [n_head]
    float* state;              // [n_head][head_dim][state_size]
    float* y;                  // [rows][inner]
    int rows;
    int n_head;
    int head_dim;
    int groups;
    int state_size;
    int inner;
    int conv_dim;
    int in_proj_width;
    int dt_offset;
};

__global__ void __launch_bounds__(128) mamba_scan_kernel(MambaScanDev d) {
    __shared__ float warp_red[4];
    const int H = d.n_head, P = d.head_dim, N = d.state_size, G = d.groups;
    const int block = static_cast<int>(blockIdx.x);
    const int h = block / P;
    const int p = block % P;
    if (h >= H) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = h / (H / G);
    const int64_t base = (static_cast<int64_t>(h) * P + p) * N;
    const int n0 = tid;
    const int n1 = tid + 128;
    float s0 = 0.0f, s1 = 0.0f;
    if (n0 < N) s0 = d.state[base + n0];
    if (n1 < N) s1 = d.state[base + n1];
    const float A = d.ssm_a[h];
    const float D = d.ssm_d[h];
    const float bias = d.dt_bias[h];
    for (int t = 0; t < d.rows; ++t) {
        // Mamba-2 time step: softplus(dt_raw + dt_bias), NEVER clamped at a time_step_min floor.
        const float dt = amp_mamba2_dt(d.in_proj[static_cast<int64_t>(t) * d.in_proj_width + d.dt_offset + h], bias);
        const float dA = expf(dt * A);
        const float x = d.xbc[static_cast<int64_t>(t) * d.conv_dim + h * P + p];
        const float dtx = dt * x;
        float acc = 0.0f;
        if (n0 < N) {
            const float b = d.xbc[static_cast<int64_t>(t) * d.conv_dim + d.inner + g * N + n0];
            const float c = d.xbc[static_cast<int64_t>(t) * d.conv_dim + d.inner + G * N + g * N + n0];
            s0 = amp_mamba2_step(s0, dA, dtx, b);
            acc = fmaf(s0, c, acc);
        }
        if (n1 < N) {
            const float b = d.xbc[static_cast<int64_t>(t) * d.conv_dim + d.inner + g * N + n1];
            const float c = d.xbc[static_cast<int64_t>(t) * d.conv_dim + d.inner + G * N + g * N + n1];
            s1 = amp_mamba2_step(s1, dA, dtx, b);
            acc = fmaf(s1, c, acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (lane == 0) warp_red[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            const float total = (warp_red[0] + warp_red[1]) + (warp_red[2] + warp_red[3]);
            d.y[static_cast<int64_t>(t) * d.inner + h * P + p] = fmaf(D, x, total);
        }
        __syncthreads();
    }
    if (n0 < N) d.state[base + n0] = s0;
    if (n1 < N) d.state[base + n1] = s1;
}

struct MambaNormDev {
    const float* y;            // [rows][inner]
    const float* z;            // in_proj [rows][in_proj_width], z at row base
    float* out;                // [rows][inner] (may alias y)
    const float* ssm_norm;     // [inner] group-major fp32 (takes precedence)
    const void* norm_data;     // WeightPlan device buffer F32/F16/BF16 flat [inner]
    QuantFormat norm_fmt;
    int rows;
    int inner;
    int groups;
    int group_size;
    int z_stride;
    float eps;
};

__device__ __forceinline__ float mamba_norm_weight(const MambaNormDev& d, int c) {
    if (d.ssm_norm != nullptr) return d.ssm_norm[c];
    if (d.norm_data == nullptr) return 1.0f;
    switch (d.norm_fmt) {
        case QuantFormat::F32:
            return reinterpret_cast<const float*>(d.norm_data)[c];
        case QuantFormat::F16:
            return amp_fp16_to_f32(reinterpret_cast<const uint16_t*>(d.norm_data)[c]);
        case QuantFormat::BF16:
            return amp_bf16_to_f32(reinterpret_cast<const uint16_t*>(d.norm_data)[c]);
        default:
            return 1.0f;
    }
}

__global__ void __launch_bounds__(128) mamba_gated_norm_kernel(MambaNormDev d) {
    __shared__ float warp_red[4];
    const int t = static_cast<int>(blockIdx.x);
    const int grp = static_cast<int>(blockIdx.y);
    if (t >= d.rows || grp >= d.groups) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gs = d.group_size;
    const int c0 = grp * gs;
    const float* yr = d.y + static_cast<int64_t>(t) * d.inner + c0;
    const float* zr = d.z + static_cast<int64_t>(t) * d.z_stride + c0;
    float ss = 0.0f;
    for (int i = tid; i < gs; i += 128) {
        const float v = yr[i] * amp_silu(zr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if (lane == 0) warp_red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        const float total = (warp_red[0] + warp_red[1]) + (warp_red[2] + warp_red[3]);
        warp_red[0] = rsqrtf(total / static_cast<float>(gs) + d.eps);
    }
    __syncthreads();
    const float scale = warp_red[0];
    float* orow = d.out + static_cast<int64_t>(t) * d.inner + c0;
    for (int i = tid; i < gs; i += 128) {
        const float v = yr[i] * amp_silu(zr[i]);
        orow[i] = v * scale * mamba_norm_weight(d, c0 + i);
    }
}

GemmLaunchArgs mamba_gemm(const void* w, QuantFormat fmt, int64_t row_bytes, const float* scales, int64_t out_dim,
                          int64_t in_dim) {
    GemmLaunchArgs g;
    g.weight = w;
    g.fmt = fmt;
    g.row_bytes = row_bytes;
    g.scales = scales;
    g.out_dim = out_dim;
    g.in_dim = in_dim;
    return g;
}

unsigned ceil_div_u(unsigned a, unsigned b) { return (a + b - 1) / b; }

}  // namespace

Result launch_mamba_mixer(void* stream, const MixerLaunchArgs& a) {
    const MixerShape& s = a.shape;
    if (s.kind != MixerKind::Mamba) return error("ampere mixer: launch_mamba_mixer called for non-Mamba shape");
    if (a.x == nullptr || a.out == nullptr || a.rows <= 0) return error("ampere mixer: invalid x/out/rows");
    if (s.n_embd <= 0 || s.n_head <= 0 || s.head_dim <= 0 || s.inner_size <= 0 || s.state_size <= 0 ||
        s.group_count <= 0) {
        return error("ampere mixer: invalid Mamba shape");
    }
    if (s.inner_size != s.n_head * s.head_dim || s.n_head % s.group_count != 0) {
        return error("ampere mixer: Mamba inner_size/group_count geometry invalid");
    }
    if (s.conv_width < 1 || s.conv_width > 8) return refused("ampere mixer: Mamba conv_width outside 1..8");
    if (s.state_size > 256) return refused("ampere mixer: Mamba state_size > 256 unsupported");
    if ((a.flags & ~kMixerFlagNoDtClamp) != 0) return refused("ampere mixer: unknown Mamba plan flags");
    if (a.dt_bias == nullptr || a.ssm_a == nullptr || a.ssm_d == nullptr) {
        return error("ampere mixer: Mamba dt_bias/ssm_a/ssm_d missing");
    }
    if (a.norm_eps <= 0.0f) return error("ampere mixer: Mamba norm_eps must be > 0");
    if (a.qkv_w == nullptr || a.conv_w == nullptr || a.out_w == nullptr) {
        return error("ampere mixer: Mamba weight pointer missing");
    }
    if (!amp_format_is_supported(a.qkv_fmt) || !amp_format_is_supported(a.conv_fmt) ||
        !amp_format_is_supported(a.out_fmt)) {
        return refused("ampere mixer: unsupported Mamba weight format");
    }
    const int64_t inner = s.inner_size;
    const int64_t G = s.group_count;
    const int64_t N = s.state_size;
    const int64_t H = s.n_head;
    const int64_t P = s.head_dim;
    const int64_t conv_dim = inner + 2 * G * N;
    const int64_t in_proj_width = inner + conv_dim + H;
    if (a.qkv_rows != in_proj_width || a.qkv_cols != s.n_embd || a.conv_rows != conv_dim ||
        a.conv_cols != s.conv_width || a.out_rows != s.n_embd || a.out_cols != inner) {
        return error("ampere mixer: Mamba weight shape does not match MixerShape");
    }
    if (a.qkv_work == nullptr || a.xbc_work == nullptr || a.y_work == nullptr) {
        return error("ampere mixer: Mamba scratch partitions are null");
    }
    if (a.ssm_norm == nullptr && a.norm_data == nullptr) {
        return error("ampere mixer: Mamba ssm_norm missing");
    }
    if (a.ssm_norm == nullptr && a.norm_fmt != QuantFormat::F32 && a.norm_fmt != QuantFormat::F16 &&
        a.norm_fmt != QuantFormat::BF16) {
        return refused("ampere mixer: Mamba norm WeightPlan format must be F32/F16/BF16");
    }
    const int64_t state_floats =
        (static_cast<int64_t>(s.conv_width) - 1) * conv_dim + H * P * N;
    if (a.state == nullptr || a.state_bytes < state_floats * 4) {
        return refused("ampere mixer: state buffer missing or smaller than " + std::to_string(state_floats * 4) +
                       " bytes");
    }
    float* state = static_cast<float*>(a.state);
    float* conv_state = state;
    float* scan_state = state + (static_cast<int64_t>(s.conv_width) - 1) * conv_dim;

    // 1) in_proj (ssm_in) -> [rows][in_proj_width] z | xBC | dt
    GemmLaunchArgs g = mamba_gemm(a.qkv_w, a.qkv_fmt, a.qkv_row_bytes, a.qkv_scales, a.qkv_rows, a.qkv_cols);
    g.x = a.x;
    g.x_stride = s.n_embd;
    g.out = a.qkv_work;
    g.out_stride = in_proj_width;
    g.rows = a.rows;
    Result r = launch_gemm(stream, g);
    if (!r.ok()) return r;

    int ce = 0, cb = 0;
    if (!amp_format_geometry(a.conv_fmt, ce, cb)) return error("ampere mixer: invalid conv1d weight format");
    MambaConvDev conv{};
    conv.in_proj = a.qkv_work;
    conv.conv_w = static_cast<const uint8_t*>(a.conv_w);
    conv.conv_fmt = a.conv_fmt;
    conv.conv_row_bytes = a.conv_row_bytes > 0 ? a.conv_row_bytes : amp_format_row_bytes(a.conv_fmt, a.conv_cols);
    conv.conv_block_elems = ce;
    conv.conv_block_bytes = cb;
    conv.conv_bias = a.conv_bias;
    conv.xbc_out = a.xbc_work;
    conv.conv_state = conv_state;
    conv.rows = a.rows;
    conv.in_proj_width = static_cast<int>(in_proj_width);
    conv.inner = static_cast<int>(inner);
    conv.conv_dim = static_cast<int>(conv_dim);
    conv.conv_width = s.conv_width;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    mamba_conv_silu_kernel<<<ceil_div_u(static_cast<unsigned>(conv_dim), 256), 256, 0, st>>>(conv);
    r = check_launch(stream, "mamba_conv_silu");
    if (!r.ok()) return r;

    // 2) selective scan with grouped B/C (no dt clamp)
    MambaScanDev scan{};
    scan.xbc = a.xbc_work;
    scan.in_proj = a.qkv_work;
    scan.ssm_a = a.ssm_a;
    scan.ssm_d = a.ssm_d;
    scan.dt_bias = a.dt_bias;
    scan.state = scan_state;
    scan.y = a.y_work;
    scan.rows = a.rows;
    scan.n_head = static_cast<int>(H);
    scan.head_dim = static_cast<int>(P);
    scan.groups = static_cast<int>(G);
    scan.state_size = static_cast<int>(N);
    scan.inner = static_cast<int>(inner);
    scan.conv_dim = static_cast<int>(conv_dim);
    scan.in_proj_width = static_cast<int>(in_proj_width);
    scan.dt_offset = static_cast<int>(inner + conv_dim);
    mamba_scan_kernel<<<static_cast<unsigned>(H * P), 128, 0, st>>>(scan);
    r = check_launch(stream, "mamba_scan");
    if (!r.ok()) return r;

    // 3) gated grouped RMSNorm (gate = silu(z) before normalization)
    if (a.ssm_norm == nullptr && a.norm_data != nullptr &&
        !(a.norm_fmt == QuantFormat::F32 || a.norm_fmt == QuantFormat::F16 || a.norm_fmt == QuantFormat::BF16)) {
        return refused("ampere mixer: Mamba norm WeightPlan format must be F32/F16/BF16");
    }
    MambaNormDev norm{};
    norm.y = a.y_work;
    norm.z = a.qkv_work;
    norm.out = a.y_work;
    norm.ssm_norm = a.ssm_norm;
    norm.norm_data = a.norm_data;
    norm.norm_fmt = a.norm_fmt;
    norm.rows = a.rows;
    norm.inner = static_cast<int>(inner);
    norm.groups = static_cast<int>(G);
    norm.group_size = static_cast<int>(inner / G);
    norm.z_stride = static_cast<int>(in_proj_width);
    norm.eps = a.norm_eps;
    mamba_gated_norm_kernel<<<dim3(static_cast<unsigned>(a.rows), static_cast<unsigned>(G)), 128, 0, st>>>(norm);
    r = check_launch(stream, "mamba_gated_norm");
    if (!r.ok()) return r;

    // 4) out projection (ssm_out) [n_embd][inner]
    g = mamba_gemm(a.out_w, a.out_fmt, a.out_row_bytes, a.out_scales, a.out_rows, a.out_cols);
    g.x = a.y_work;
    g.x_stride = inner;
    g.out = a.out;
    g.out_stride = s.n_embd;
    g.rows = a.rows;
    return launch_gemm(stream, g);
}

}  // namespace basalt::backend::arch::ampere
