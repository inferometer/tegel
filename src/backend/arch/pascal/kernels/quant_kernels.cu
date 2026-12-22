// src/backend/arch/pascal/kernels/quant_kernels.cu - codec/quant/KV kernels and device warmup for Pascal sm_60/sm_61.
#include "../pascal.hpp"

#include "pas_cvt.cuh"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::pascal {
namespace {

__global__ void pascal_warm_sentinel(float* p) {
    if (p != nullptr && threadIdx.x == 0 && blockIdx.x == 0) p[0] = 0.0f;
}

// ---- activation quantize -------------------------------------------------------------------------------------

// One warp per 32-element block (Q8_0 block = 34 B, Q8_1 block = 36 B: fp16 d, fp16 s, int8 q[32]).
__global__ void quantize_q8_blocks_kernel(const float* __restrict__ x, uint8_t* __restrict__ out, int64_t rows,
                                          int64_t cols, int block_bytes, bool is_q8_1) {
    const int64_t row = blockIdx.y;
    const int64_t blk = blockIdx.x;
    if (row >= rows || blk * 32 >= cols) return;
    const int lane = threadIdx.x & 31;
    const int64_t j = blk * 32 + lane;
    const float v = j < cols ? x[row * cols + j] : 0.0f;
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    float qf = roundf(v * id);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    const int8_t q = static_cast<int8_t>(qf);
    uint8_t* dst = out + (row * ((cols + 31) / 32) + blk) * block_bytes;
    if (lane == 0) {
        const __half hd = __float2half_rn(d);
        *reinterpret_cast<uint16_t*>(dst) = *reinterpret_cast<const uint16_t*>(&hd);
        if (is_q8_1) {
            float sumq = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int64_t jj = blk * 32 + i;
                const float vv = jj < cols ? x[row * cols + jj] : 0.0f;
                float qq = roundf(vv * id);
                if (qq > 127.0f) qq = 127.0f;
                if (qq < -127.0f) qq = -127.0f;
                sumq += qq;
            }
            const __half hs = __float2half_rn(sumq * d);
            *reinterpret_cast<uint16_t*>(dst + 2) = *reinterpret_cast<const uint16_t*>(&hs);
        }
    }
    dst[(is_q8_1 ? 4 : 2) + lane] = static_cast<uint8_t>(q);
}

// Per-row int8 quantization with a single fp32 row scale (max_abs / 127), block 128 threads per row.
__global__ void quantize_i8_rows_kernel(const float* __restrict__ x, int8_t* __restrict__ out,
                                        float* __restrict__ row_scales, int64_t rows, int64_t cols) {
    __shared__ float red[128];
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    float amax = 0.0f;
    for (int64_t j = tid; j < cols; j += blockDim.x) {
        const float a = fabsf(x[row * cols + j]);
        if (a > amax) amax = a;
    }
    red[tid] = amax;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
        __syncthreads();
    }
    const float mx = red[0];
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (tid == 0 && row_scales != nullptr) row_scales[row] = scale;
    for (int64_t j = tid; j < cols; j += blockDim.x) {
        float q = roundf(x[row * cols + j] * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        out[row * cols + j] = static_cast<int8_t>(q);
    }
}

__global__ void quantize_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const __half h = __float2half_rn(x[i]);
    out[i] = *reinterpret_cast<const uint16_t*>(&h);
}

__global__ void quantize_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = pas_f32_to_bf16(x[i]);
}

// ---- dequantize rows -----------------------------------------------------------------------------------------

__global__ void dequantize_rows_kernel(const uint8_t* __restrict__ src, float* __restrict__ out, int64_t total,
                                       int64_t cols, QuantFormat fmt, int block_elems, int block_bytes,
                                       int64_t row_bytes, const float* __restrict__ scales) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / cols;
    const int64_t col = i % cols;
    const int64_t blk = col / block_elems;
    const int elem = static_cast<int>(col % block_elems);
    const uint8_t* blk_ptr = src + row * row_bytes + blk * block_bytes;
    float v = pas_decode_elem(fmt, blk_ptr, elem);
    if (scales != nullptr) {
        if (pas_format_uses_row_scales(fmt)) {
            v *= scales[row];
        } else {
            v *= scales[0];
        }
    }
    out[i] = v;
}

// ---- KV encode/decode ----------------------------------------------------------------------------------------

struct KvCell {
    void* k = nullptr;
    void* v = nullptr;
    const float* ks = nullptr;
    const float* vs = nullptr;
};

__device__ __forceinline__ int64_t kv_slot(const KvCacheView& kv, int64_t logical) {
    return kv.capacity > 0 ? (kv.cell0 + logical) % kv.capacity : kv.cell0 + logical;
}

__device__ __forceinline__ KvCell kv_cell_for(const KvCacheView& kv, int64_t logical) {
    KvCell c;
    if (logical >= kv.far.from) {
        c.k = kv.far.k;
        c.v = kv.far.v;
        c.ks = static_cast<const float*>(kv.far.k_scales);
        c.vs = static_cast<const float*>(kv.far.v_scales);
    } else {
        c.k = kv.k;
        c.v = kv.v;
        c.ks = static_cast<const float*>(kv.k_scales);
        c.vs = static_cast<const float*>(kv.v_scales);
    }
    return c;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ void kv_store_elem(uint8_t* base, float* scales, int64_t slot, int n_kv, int head,
                                              int dim, int head_dim, KvFormat fmt, float val, bool have_scale,
                                              float scale) {
    const int64_t off = slot * static_cast<int64_t>(n_kv) * head_dim + static_cast<int64_t>(head) * head_dim + dim;
    switch (fmt) {
        case KvFormat::F32:
            reinterpret_cast<float*>(base)[off] = val;
            break;
        case KvFormat::F16: {
            const __half h = __float2half_rn(val);
            reinterpret_cast<uint16_t*>(base)[off] = *reinterpret_cast<const uint16_t*>(&h);
            break;
        }
        case KvFormat::INT8: {
            float q = roundf(val / scale);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            reinterpret_cast<int8_t*>(base)[off] = static_cast<int8_t>(q);
            break;
        }
        default:
            break;
    }
    (void)scales;
    (void)have_scale;
}

__device__ __forceinline__ float kv_load_elem(const uint8_t* base, const float* scales, int64_t slot, int n_kv,
                                              int head, int dim, int head_dim, KvFormat fmt, float scale_unused) {
    const int64_t off = slot * static_cast<int64_t>(n_kv) * head_dim + static_cast<int64_t>(head) * head_dim + dim;
    switch (fmt) {
        case KvFormat::F32:
            return reinterpret_cast<const float*>(base)[off];
        case KvFormat::F16:
            return pas_fp16_to_f32(reinterpret_cast<const uint16_t*>(base)[off]);
        case KvFormat::INT8: {
            if (scales == nullptr) return static_cast<float>(reinterpret_cast<const int8_t*>(base)[off]);
            const int groups = head_dim / 64;
            const uint8_t* sb = reinterpret_cast<const uint8_t*>(scales);
            const int64_t so = ((slot * static_cast<int64_t>(n_kv) + head) * groups + (dim / 64)) * 2;
            const uint16_t bits = static_cast<uint16_t>(sb[so] | (static_cast<uint16_t>(sb[so + 1]) << 8));
            return static_cast<float>(reinterpret_cast<const int8_t*>(base)[off]) * pas_fp16_to_f32(bits);
        }
        default:
            return 0.0f;
    }
    (void)scale_unused;
}

// One warp per (cell, kv_head): encode the head_dim values of one cell into the cache (INT8 per-64 fp16 scales).
__global__ void kv_encode_kernel(const float* __restrict__ src, KvCacheView kv, int64_t cells, bool is_key,
                                 int64_t logical0, int64_t row_stride_floats) {
    const int64_t cell = blockIdx.x;
    const int head = blockIdx.y;
    if (cell >= cells || head >= kv.n_kv) return;
    const int lane = threadIdx.x & 31;
    const int64_t logical = logical0 + cell;
    const int64_t slot = kv_slot(kv, logical);
    KvCell c = kv_cell_for(kv, logical);
    uint8_t* base = static_cast<uint8_t*>(is_key ? c.k : c.v);
    const float* row = src + cell * row_stride_floats + static_cast<int64_t>(head) * kv.head_dim;
    if (kv.format == KvFormat::INT8) {
        uint8_t* sc = reinterpret_cast<uint8_t*>(const_cast<float*>(is_key ? c.ks : c.vs));
        const int groups = kv.head_dim / 64;
        const int64_t cell_off = slot * static_cast<int64_t>(kv.n_kv) * kv.head_dim +
                                 static_cast<int64_t>(head) * kv.head_dim;
        for (int g = 0; g < groups; ++g) {
            const int base_i = g * 64;
            float mx = 0.0f;
            for (int k = lane; k < 64; k += 32) {
                const float a = fabsf(row[base_i + k]);
                if (a > mx) mx = a;
            }
            mx = warp_max(mx);
            const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
            if (lane == 0 && sc != nullptr) {
                const uint16_t bits = basalt::kernels::f16_from_f32(scale);
                const int64_t so = ((slot * static_cast<int64_t>(kv.n_kv) + head) * groups + g) * 2;
                sc[so] = static_cast<uint8_t>(bits & 0xFFu);
                sc[so + 1] = static_cast<uint8_t>(bits >> 8);
            }
            for (int k = lane; k < 64; k += 32) {
                float q = roundf(row[base_i + k] / scale);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                reinterpret_cast<int8_t*>(base)[cell_off + base_i + k] = static_cast<int8_t>(q);
            }
        }
        return;
    }
    for (int d = lane; d < kv.head_dim; d += 32) {
        kv_store_elem(base, nullptr, slot, kv.n_kv, head, d, kv.head_dim, kv.format, row[d], false, 1.0f);
    }
}

__global__ void kv_decode_kernel(KvCacheView kv, float* __restrict__ dst, int64_t cells, bool is_key,
                                 int64_t logical0, int64_t row_stride_floats) {
    const int64_t cell = blockIdx.x;
    const int head = blockIdx.y;
    if (cell >= cells || head >= kv.n_kv) return;
    const int lane = threadIdx.x & 31;
    const int64_t logical = logical0 + cell;
    const int64_t slot = kv_slot(kv, logical);
    KvCell c = kv_cell_for(kv, logical);
    const uint8_t* base = static_cast<const uint8_t*>(is_key ? c.k : c.v);
    const float* scales = is_key ? c.ks : c.vs;
    float* row = dst + cell * row_stride_floats + static_cast<int64_t>(head) * kv.head_dim;
    for (int d = lane; d < kv.head_dim; d += 32) {
        row[d] = kv_load_elem(base, scales, slot, kv.n_kv, head, d, kv.head_dim, kv.format, 1.0f);
    }
}

uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

}  // namespace

Result check_launch(void* /*stream*/, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return error(std::string("pascal CUDA launch failed (") + (what != nullptr ? what : "?") + "): " +
                 cudaGetErrorString(e));
}

Result warm_kernels(Device& device) {
    PascalDeviceState* st = device_state(device);
    if (st == nullptr) return error("pascal warm: device state missing");
    if (device.caps().device_index < 0) return {};  // host-only device (tests/planning): nothing to warm
    // Validate before graph capture that the compiled kernel image is usable on this device (WS2 §4.2 step 3).
    cudaFuncAttributes attr{};
    const cudaError_t e = cudaFuncGetAttributes(&attr, pascal_warm_sentinel);
    if (e != cudaSuccess) {
        return error(std::string("pascal warm: no usable compiled kernel image for ") +
                     caps_summary(device.caps()) + ": " + cudaGetErrorString(e));
    }
    if (attr.binaryVersion > 0 && attr.binaryVersion > st->cc) {
        return error("pascal warm: kernel binary version " + std::to_string(attr.binaryVersion) +
                     " cannot run on cc " + std::to_string(st->cc));
    }
    return {};
}

Result launch_zero(void* stream, void* ptr, int64_t bytes) {
    if (bytes <= 0) return {};
    if (ptr == nullptr) return error("pascal zero: null pointer");
    const cudaError_t e = cudaMemsetAsync(ptr, 0, static_cast<size_t>(bytes), static_cast<cudaStream_t>(stream));
    if (e != cudaSuccess) return error(std::string("pascal zero: cudaMemsetAsync failed: ") + cudaGetErrorString(e));
    return {};
}

Result launch_quantize_act(void* stream, const QuantizeKernelArgs& a, float* scratch) {
    (void)scratch;
    if (a.x == nullptr || a.out == nullptr || a.rows <= 0 || a.cols <= 0) {
        return error("pascal quantize_act: missing x/out or rows/cols");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t total = a.rows * a.cols;
    switch (a.dst_fmt) {
        case QuantFormat::Q8_0: {
            if (a.cols % 32 != 0) {
                // partial last block supported by the kernel; blocks count ceil
            }
            const dim3 grid(static_cast<unsigned>(ceil_div_u64(static_cast<uint64_t>(a.cols), 32)),
                            static_cast<unsigned>(a.rows));
            quantize_q8_blocks_kernel<<<grid, 32, 0, s>>>(a.x, static_cast<uint8_t*>(a.out), a.rows, a.cols, 34,
                                                          false);
            break;
        }
        case QuantFormat::Q8_1: {
            const dim3 grid(static_cast<unsigned>(ceil_div_u64(static_cast<uint64_t>(a.cols), 32)),
                            static_cast<unsigned>(a.rows));
            quantize_q8_blocks_kernel<<<grid, 32, 0, s>>>(a.x, static_cast<uint8_t*>(a.out), a.rows, a.cols, 36,
                                                          true);
            break;
        }
        case QuantFormat::I8: {
            quantize_i8_rows_kernel<<<static_cast<unsigned>(a.rows), 128, 0, s>>>(
                a.x, static_cast<int8_t*>(a.out), a.row_scales, a.rows, a.cols);
            break;
        }
        case QuantFormat::F16: {
            quantize_f16_kernel<<<static_cast<unsigned>(ceil_div_u64(static_cast<uint64_t>(total), 256)), 256, 0, s>>>(
                a.x, static_cast<uint16_t*>(a.out), total);
            break;
        }
        case QuantFormat::BF16: {
            quantize_bf16_kernel<<<static_cast<unsigned>(ceil_div_u64(static_cast<uint64_t>(total), 256)), 256, 0, s>>>(
                a.x, static_cast<uint16_t*>(a.out), total);
            break;
        }
        default:
            return refused(std::string("pascal quantize_act: unsupported dst format ") +
                           quant_format_name(a.dst_fmt));
    }
    return check_launch(stream, "quantize_act");
}

Result launch_dequantize_rows(void* stream, const DequantizeKernelArgs& a) {
    if (a.src == nullptr || a.out == nullptr || a.rows <= 0 || a.cols <= 0) {
        return error("pascal dequantize_rows: missing src/out or rows/cols");
    }
    if (!pas_format_is_supported(a.src_fmt)) {
        return refused(std::string("pascal dequantize_rows: unsupported format ") + quant_format_name(a.src_fmt));
    }
    int elems = 0, bytes = 0;
    if (!pas_format_geometry(a.src_fmt, elems, bytes)) {
        return refused(std::string("pascal dequantize_rows: no block geometry for ") +
                       quant_format_name(a.src_fmt));
    }
    const int64_t row_bytes = pas_format_row_bytes(a.src_fmt, a.cols);
    const int64_t total = a.rows * a.cols;
    const unsigned blocks = static_cast<unsigned>(ceil_div_u64(static_cast<uint64_t>(total), 256));
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dequantize_rows_kernel<<<blocks, 256, 0, s>>>(static_cast<const uint8_t*>(a.src), a.out, total, a.cols,
                                                  a.src_fmt, elems, bytes, row_bytes, a.scales);
    return check_launch(stream, "dequantize_rows");
}

Result launch_kv_encode(void* stream, const KvEncodeKernelArgs& a) {
    if (a.src == nullptr || a.cells <= 0 || a.kv.n_kv <= 0 || a.kv.head_dim <= 0) {
        return error("pascal kv_encode: invalid args");
    }
    if (a.kv.format != KvFormat::F32 && a.kv.format != KvFormat::F16 && a.kv.format != KvFormat::INT8) {
        return refused("pascal kv_encode: unsupported KV format");
    }
    if (a.kv.format == KvFormat::INT8) {
        if (a.kv.head_dim % 64 != 0) {
            return refused("pascal kv_encode: INT8 KV requires head_dim to be a multiple of 64 (per-64 scales)");
        }
        if ((a.is_key ? a.kv.k_scales : a.kv.v_scales) == nullptr) {
            return error("pascal kv_encode: INT8 KV requires k_scales/v_scales buffers");
        }
        if (a.kv.far.from != INT64_MAX &&
            (a.is_key ? a.kv.far.k_scales : a.kv.far.v_scales) == nullptr) {
            return error("pascal kv_encode: INT8 far KV requires far scale buffers");
        }
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.cells), static_cast<unsigned>(a.kv.n_kv));
    const int64_t stride = a.cell_stride_floats > 0 ? a.cell_stride_floats
                                                     : static_cast<int64_t>(a.kv.n_kv) * a.kv.head_dim;
    kv_encode_kernel<<<grid, 32, 0, s>>>(a.src, a.kv, a.cells, a.is_key, a.cell0, stride);
    return check_launch(stream, "kv_encode");
}

Result launch_kv_decode(void* stream, const KvDecodeKernelArgs& a) {
    if (a.dst == nullptr || a.cells <= 0 || a.kv.n_kv <= 0 || a.kv.head_dim <= 0) {
        return error("pascal kv_decode: invalid args");
    }
    if (a.kv.format == KvFormat::INT8 && a.kv.head_dim % 64 != 0) {
        return refused("pascal kv_decode: INT8 KV requires head_dim to be a multiple of 64 (per-64 scales)");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.cells), static_cast<unsigned>(a.kv.n_kv));
    const int64_t stride = a.cell_stride_floats > 0 ? a.cell_stride_floats
                                                     : static_cast<int64_t>(a.kv.n_kv) * a.kv.head_dim;
    kv_decode_kernel<<<grid, 32, 0, s>>>(a.kv, a.dst, a.cells, a.is_key, a.cell0, stride);
    return check_launch(stream, "kv_decode");
}

}  // namespace basalt::backend::arch::pascal
