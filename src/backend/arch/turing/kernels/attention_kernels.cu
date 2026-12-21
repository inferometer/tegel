// src/backend/arch/turing/kernels/attention_kernels.cu - generic GQA attention stage for Turing (sm_75):
// projections (generic quant GEMM), optional q/k RMSNorm + RoPE, KV cache write (F32/F16/INT8), online-softmax
// GQA attention (sliding window, pos_dev), optional Qwen4-style q|gate output gating, output projection.
//
// Correctness-first generic implementation using only sm_75-safe scalar/shuffle math. It does not use cp.async,
// TMA, clusters, BF16/FP8/FP4 hardware, or sm_80 `__reduce_*_sync`; the projections route through launch_gemm
// (which has Turing IMMA/dp4a/HMMA paths for Q8_0/I8/F16). Tuned Turing attention kernels from
// Wixely/Basalt-Turing (Sandstone qsa/gqa half_mma) and hicaonmb/basalt-turing are model-extension donors for a later
// pass, not part of this generic stage.
#include "../turing.hpp"

#include "cvt_turing.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::turing {
namespace {

struct KvRef {
    void* k;
    void* v;
    const float* ks;
    const float* vs;
};

__device__ __forceinline__ int64_t attn_cell0(const KvCacheView& kv) {
    // T0 captured-window contract: cell0_dev overrides the host cell0 scalar.
    return kv.cell0_dev != nullptr ? static_cast<int64_t>(*kv.cell0_dev) : kv.cell0;
}

__device__ __forceinline__ int64_t attn_slot(const KvCacheView& kv, int64_t logical) {
    const int64_t c0 = attn_cell0(kv);
    return kv.capacity > 0 ? (c0 + logical) % kv.capacity : c0 + logical;
}

__device__ __forceinline__ KvRef attn_kv_for(const KvCacheView& kv, int64_t logical) {
    KvRef c;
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

__device__ __forceinline__ float attn_kv_load(const KvCacheView& kv, bool is_key, int64_t logical, int kv_head,
                                              int dim) {
    const int64_t slot = attn_slot(kv, logical);
    const KvRef c = attn_kv_for(kv, logical);
    const uint8_t* base = static_cast<const uint8_t*>(is_key ? c.k : c.v);
    const float* scales = is_key ? c.ks : c.vs;
    const int64_t off = slot * static_cast<int64_t>(kv.n_kv) * kv.head_dim +
                        static_cast<int64_t>(kv_head) * kv.head_dim + dim;
    switch (kv.format) {
        case KvFormat::F32:
            return reinterpret_cast<const float*>(base)[off];
        case KvFormat::F16:
            return tur_fp16_to_f32(reinterpret_cast<const uint16_t*>(base)[off]);
        case KvFormat::INT8: {
            // Shared codec INT8 layout: fp16 scale per 64 values, [slot][n_kv][head_dim/64].
            if (scales == nullptr) return static_cast<float>(reinterpret_cast<const int8_t*>(base)[off]);
            const int groups = kv.head_dim / 64;
            const uint8_t* sb = reinterpret_cast<const uint8_t*>(scales);
            const int64_t so = ((slot * static_cast<int64_t>(kv.n_kv) + kv_head) * groups + (dim / 64)) * 2;
            const uint16_t bits = static_cast<uint16_t>(sb[so] | (static_cast<uint16_t>(sb[so + 1]) << 8));
            const float sc = tur_fp16_to_f32(bits);
            return static_cast<float>(reinterpret_cast<const int8_t*>(base)[off]) * sc;
        }
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_xor(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

// One warp encodes one (logical cell, kv_head) row slice into the cache (F32/F16 direct, INT8 per-64-values fp16
// scale `(slot*n_kv + head)*(head_dim/64) + g`). All lanes must call this together (warp_collective for INT8).
__device__ __forceinline__ void kv_encode_head_warp(const KvCacheView& kv, bool is_key, int64_t logical,
                                                   int kv_head, const float* row, int head_dim, int lane) {
    const int64_t slot = attn_slot(kv, logical);
    const KvRef c = attn_kv_for(kv, logical);
    uint8_t* base = static_cast<uint8_t*>(is_key ? c.k : c.v);
    const int64_t cell_off = slot * static_cast<int64_t>(kv.n_kv) * head_dim +
                             static_cast<int64_t>(kv_head) * head_dim;
    if (kv.format == KvFormat::F32) {
        for (int i = lane; i < head_dim; i += 32) reinterpret_cast<float*>(base)[cell_off + i] = row[i];
        return;
    }
    if (kv.format == KvFormat::F16) {
        for (int i = lane; i < head_dim; i += 32) {
            const __half h = __float2half_rn(row[i]);
            reinterpret_cast<uint16_t*>(base)[cell_off + i] = *reinterpret_cast<const uint16_t*>(&h);
        }
        return;
    }
    if (kv.format == KvFormat::INT8) {
        const int groups = head_dim / 64;
        uint8_t* sc = reinterpret_cast<uint8_t*>(const_cast<float*>(is_key ? c.ks : c.vs));
        for (int g = 0; g < groups; ++g) {
            const int base_i = g * 64;
            float mx = 0.0f;
            for (int k = lane; k < 64; k += 32) {
                const float a = fabsf(row[base_i + k]);
                if (a > mx) mx = a;
            }
            mx = warp_max_xor(mx);
            const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
            if (lane == 0 && sc != nullptr) {
                const __half hs = __float2half_rn(scale);
                const uint16_t bits = *reinterpret_cast<const uint16_t*>(&hs);
                const int64_t so = ((slot * static_cast<int64_t>(kv.n_kv) + kv_head) * groups + g) * 2;
                sc[so] = static_cast<uint8_t>(bits & 0xFF);
                sc[so + 1] = static_cast<uint8_t>(bits >> 8);
            }
            for (int k = lane; k < 64; k += 32) {
                float q = roundf(row[base_i + k] / scale);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                reinterpret_cast<int8_t*>(base)[cell_off + base_i + k] = static_cast<int8_t>(q);
            }
        }
    }
}

struct AttnPrepDev {
    float* q_work;
    float* k_work;
    int64_t q_width;
    int64_t k_width;
    int rows;
    int n_head;
    int n_kv;
    int head_dim;
    bool gated;
    const float* q_norm;
    const float* k_norm;
    RopeDesc rope;
    int rot;
    int64_t pos0;
    const int32_t* pos_dev;
};

__global__ void __launch_bounds__(128) attention_qk_prep_kernel(AttnPrepDev d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= d.rows) return;
    const int64_t pos = d.pos_dev != nullptr ? static_cast<int64_t>(d.pos_dev[row]) : d.pos0 + row;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_head_stride = d.gated ? 2 * d.head_dim : d.head_dim;
    const int rot_half = d.rot >> 1;

    for (int h = warp; h < d.n_head; h += 4) {
        float* qh = d.q_work + static_cast<int64_t>(row) * d.q_width + static_cast<int64_t>(h) * q_head_stride;
        if (d.q_norm != nullptr) {
            float ss = 0.0f;
            for (int i = lane; i < d.head_dim; i += 32) {
                const float v = qh[i];
                ss += v * v;
            }
            ss = warp_sum_xor(ss);
            const float inv = rsqrtf(ss / static_cast<float>(d.head_dim) + 1e-6f);
            for (int i = lane; i < d.head_dim; i += 32) qh[i] = qh[i] * inv * d.q_norm[i];
        }
        for (int pair = lane; pair < rot_half; pair += 32) {
            float c, s;
            tur_rope_cos_sin(d.rope, pair, d.head_dim, static_cast<float>(pos), c, s);
            const int j = pair + rot_half;
            const float a = qh[pair];
            const float b = qh[j];
            qh[pair] = a * c - b * s;
            qh[j] = b * c + a * s;
        }
    }
    for (int h = warp; h < d.n_kv; h += 4) {
        float* kh = d.k_work + static_cast<int64_t>(row) * d.k_width + static_cast<int64_t>(h) * d.head_dim;
        if (d.k_norm != nullptr) {
            float ss = 0.0f;
            for (int i = lane; i < d.head_dim; i += 32) {
                const float v = kh[i];
                ss += v * v;
            }
            ss = warp_sum_xor(ss);
            const float inv = rsqrtf(ss / static_cast<float>(d.head_dim) + 1e-6f);
            for (int i = lane; i < d.head_dim; i += 32) kh[i] = kh[i] * inv * d.k_norm[i];
        }
        for (int pair = lane; pair < rot_half; pair += 32) {
            float c, s;
            tur_rope_cos_sin(d.rope, pair, d.head_dim, static_cast<float>(pos), c, s);
            const int j = pair + rot_half;
            const float a = kh[pair];
            const float b = kh[j];
            kh[pair] = a * c - b * s;
            kh[j] = b * c + a * s;
        }
    }
}

struct AttnKvEncodeDev {
    KvCacheView kv;
    const float* k_work;
    const float* v_work;
    int64_t k_width;
    int rows;
    int n_kv;
    int head_dim;
    int64_t pos0;
    const int32_t* pos_dev;
};

// One warp per (row, kv_head): encodes K and V of one row into the cache (INT8 per-64-values fp16 scales).
__global__ void __launch_bounds__(32) attention_kv_encode_kernel(AttnKvEncodeDev d) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (row >= d.rows || head >= d.n_kv) return;
    const int lane = threadIdx.x & 31;
    const int64_t pos = d.pos_dev != nullptr ? static_cast<int64_t>(d.pos_dev[row]) : d.pos0 + row;
    const float* krow = d.k_work + static_cast<int64_t>(row) * d.k_width + static_cast<int64_t>(head) * d.head_dim;
    const float* vrow = d.v_work + static_cast<int64_t>(row) * d.k_width + static_cast<int64_t>(head) * d.head_dim;
    kv_encode_head_warp(d.kv, true, pos, head, krow, d.head_dim, lane);
    kv_encode_head_warp(d.kv, false, pos, head, vrow, d.head_dim, lane);
}

struct AttnScoreDev {
    KvCacheView kv;
    const float* q_work;
    int64_t q_width;
    float* attn_out;
    int rows;
    int n_head;
    int n_kv;
    int head_dim;
    float scale;
    int64_t sliding_window;
    int64_t pos0;
    const int32_t* pos_dev;
};

__global__ void __launch_bounds__(128) attention_scores_kernel(AttnScoreDev d) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t total = static_cast<int64_t>(d.rows) * d.n_head;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / d.n_head);
    const int head = static_cast<int>(idx % d.n_head);
    const int group = d.n_head / d.n_kv;
    const int kv_head = group > 0 ? head / group : head % d.n_kv;
    const int q_head_stride = d.q_width / d.n_head;  // 2*head_dim when gated, else head_dim
    const float* q = d.q_work + static_cast<int64_t>(row) * d.q_width + static_cast<int64_t>(head) * q_head_stride;
    const int64_t pos = d.pos_dev != nullptr ? static_cast<int64_t>(d.pos_dev[row]) : d.pos0 + row;
    int64_t start = 0;
    if (d.sliding_window > 0 && pos - d.sliding_window + 1 > 0) start = pos - d.sliding_window + 1;

    const int nd = (d.head_dim + 31) / 32;  // <= 16 enforced by the host
    float qreg[16];
    float acc[16];
    for (int i = 0; i < nd; ++i) {
        const int dim = lane + 32 * i;
        qreg[i] = dim < d.head_dim ? q[dim] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -3.402823466e+38F;
    float l = 0.0f;
    for (int64_t p = start; p <= pos; ++p) {
        float dot = 0.0f;
        for (int i = 0; i < nd; ++i) {
            const int dim = lane + 32 * i;
            if (dim < d.head_dim) dot += qreg[i] * attn_kv_load(d.kv, true, p, kv_head, dim);
        }
        dot = warp_sum_xor(dot);
        const float score = dot * d.scale;
        const float m_new = score > m ? score : m;
        const float alpha = expf(m - m_new);
        const float pmass = expf(score - m_new);
        l = l * alpha + pmass;
        for (int i = 0; i < nd; ++i) {
            const int dim = lane + 32 * i;
            const float vv = dim < d.head_dim ? attn_kv_load(d.kv, false, p, kv_head, dim) : 0.0f;
            acc[i] = acc[i] * alpha + pmass * vv;
        }
        m = m_new;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = d.attn_out + static_cast<int64_t>(row) * d.n_head * d.head_dim +
                  static_cast<int64_t>(head) * d.head_dim;
    for (int i = 0; i < nd; ++i) {
        const int dim = lane + 32 * i;
        if (dim < d.head_dim) orow[dim] = acc[i] * inv;
    }
}

GemmLaunchArgs make_weight_gemm(const void* w, QuantFormat fmt, int64_t row_bytes, const float* scales, int64_t out_dim,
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

}  // namespace

Result launch_attention(void* stream, const AttentionKernelArgs& a) {
    if (a.x == nullptr || a.out == nullptr || a.rows <= 0) return error("turing attention: invalid call args");
    if (a.n_embd <= 0 || a.n_head <= 0 || a.n_kv <= 0 || a.head_dim <= 0) {
        return error("turing attention: invalid shape");
    }
    if (a.head_dim > 512) return error("turing attention: head_dim > 512 is not supported by the generic kernel");
    if (a.q_work == nullptr || a.k_work == nullptr || a.v_work == nullptr || a.attn_out == nullptr) {
        return error("turing attention: scratch partitions are null");
    }
    if (a.kv.n_kv != a.n_kv || a.kv.head_dim != a.head_dim) {
        return error("turing attention: KV view n_kv/head_dim does not match plan shape");
    }
    if (a.q_rows != static_cast<int64_t>(a.n_head) * a.head_dim * (a.gated_output ? 2 : 1) ||
        a.q_cols != a.n_embd) {
        return error("turing attention: q weight shape mismatch");
    }
    if (a.k_rows != static_cast<int64_t>(a.n_kv) * a.head_dim || a.k_cols != a.n_embd) {
        return error("turing attention: k weight shape mismatch");
    }
    if (a.v_rows != static_cast<int64_t>(a.n_kv) * a.head_dim || a.v_cols != a.n_embd) {
        return error("turing attention: v weight shape mismatch");
    }
    if (a.o_rows != a.n_embd || a.o_cols != static_cast<int64_t>(a.n_head) * a.head_dim) {
        return error("turing attention: o weight shape mismatch");
    }
    if (a.kv.format != KvFormat::F32 && a.kv.format != KvFormat::F16 && a.kv.format != KvFormat::INT8) {
        return refused("turing attention: KV format is not supported on sm_75 (use fp16/f32/int8)");
    }
    if (a.kv.format == KvFormat::INT8) {
        if (a.head_dim % 64 != 0) {
            return refused("turing attention: INT8 KV requires head_dim to be a multiple of 64 (per-64 scales)");
        }
        if (a.kv.k_scales == nullptr || a.kv.v_scales == nullptr) {
            return error("turing attention: INT8 KV requires k_scales/v_scales buffers");
        }
        if (a.kv.far.from != INT64_MAX && (a.kv.far.k_scales == nullptr || a.kv.far.v_scales == nullptr)) {
            return error("turing attention: INT8 far KV requires far.k_scales/far.v_scales buffers");
        }
    }
    const int q_width = static_cast<int>(static_cast<int64_t>(a.n_head) * a.head_dim * (a.gated_output ? 2 : 1));
    const int k_width = a.n_kv * a.head_dim;
    const float scale = a.scale > 0.0f ? a.scale : 1.0f / sqrtf(static_cast<float>(a.head_dim));

    // 1) q/k/v projections via the generic quant GEMM fallback.
    GemmLaunchArgs gq = make_weight_gemm(a.q_w, a.q_fmt, a.q_row_bytes, a.q_scales, a.q_rows, a.q_cols);
    gq.x = a.x;
    gq.x_stride = a.n_embd;
    gq.out = a.q_work;
    gq.out_stride = q_width;
    gq.rows = a.rows;
    gq.out_bf16 = false;
    Result r = launch_gemm(stream, gq);
    if (!r.ok()) return r;
    GemmLaunchArgs gk = make_weight_gemm(a.k_w, a.k_fmt, a.k_row_bytes, a.k_scales, a.k_rows, a.k_cols);
    gk.x = a.x;
    gk.x_stride = a.n_embd;
    gk.out = a.k_work;
    gk.out_stride = k_width;
    gk.rows = a.rows;
    r = launch_gemm(stream, gk);
    if (!r.ok()) return r;
    GemmLaunchArgs gv = make_weight_gemm(a.v_w, a.v_fmt, a.v_row_bytes, a.v_scales, a.v_rows, a.v_cols);
    gv.x = a.x;
    gv.x_stride = a.n_embd;
    gv.out = a.v_work;
    gv.out_stride = k_width;
    gv.rows = a.rows;
    r = launch_gemm(stream, gv);
    if (!r.ok()) return r;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    // 2) q/k norm + rope.
    AttnPrepDev prep{};
    prep.q_work = a.q_work;
    prep.k_work = a.k_work;
    prep.q_width = q_width;
    prep.k_width = k_width;
    prep.rows = a.rows;
    prep.n_head = a.n_head;
    prep.n_kv = a.n_kv;
    prep.head_dim = a.head_dim;
    prep.gated = a.gated_output;
    prep.q_norm = a.q_norm;
    prep.k_norm = a.k_norm;
    prep.rope = a.rope;
    prep.rot = a.rope.rot_dim > 0 ? a.rope.rot_dim : (a.rope.theta > 0.0f ? a.head_dim : 0);
    if ((prep.rot & 1) != 0 || prep.rot > a.head_dim) return error("turing attention: invalid rope rot_dim");
    prep.pos0 = a.pos0;
    prep.pos_dev = a.pos_dev;
    attention_qk_prep_kernel<<<static_cast<unsigned>(a.rows), 128, 0, s>>>(prep);
    r = check_launch(stream, "attention_qk_prep");
    if (!r.ok()) return r;

    // 3) KV cache write.
    AttnKvEncodeDev enc{};
    enc.kv = a.kv;
    enc.k_work = a.k_work;
    enc.v_work = a.v_work;
    enc.k_width = k_width;
    enc.rows = a.rows;
    enc.n_kv = a.n_kv;
    enc.head_dim = a.head_dim;
    enc.pos0 = a.pos0;
    enc.pos_dev = a.pos_dev;
    const dim3 enc_grid(static_cast<unsigned>(a.rows), static_cast<unsigned>(a.n_kv));
    attention_kv_encode_kernel<<<enc_grid, 32, 0, s>>>(enc);
    r = check_launch(stream, "attention_kv_encode");
    if (!r.ok()) return r;

    // 4) online-softmax GQA attention.
    AttnScoreDev sc{};
    sc.kv = a.kv;
    sc.q_work = a.q_work;
    sc.q_width = q_width;
    sc.attn_out = a.attn_out;
    sc.rows = a.rows;
    sc.n_head = a.n_head;
    sc.n_kv = a.n_kv;
    sc.head_dim = a.head_dim;
    sc.scale = scale;
    sc.sliding_window = a.sliding_window;
    sc.pos0 = a.pos0;
    sc.pos_dev = a.pos_dev;
    const unsigned score_blocks = static_cast<unsigned>((static_cast<int64_t>(a.rows) * a.n_head + 3) / 4);
    attention_scores_kernel<<<score_blocks, 128, 0, s>>>(sc);
    r = check_launch(stream, "attention_scores");
    if (!r.ok()) return r;

    // 5) gated output (attn * sigmoid(gate + out_gate_bias) per head, gate stored in the second half of each Qwen4
    // q head block).
    if (a.gated_output) {
        r = launch_gate_mul(stream, a.attn_out, a.q_work, a.attn_out, a.rows, a.n_head, a.head_dim, q_width,
                            a.out_gate_bias);
        if (!r.ok()) return r;
    }

    // 6) output projection.
    GemmLaunchArgs go = make_weight_gemm(a.o_w, a.o_fmt, a.o_row_bytes, a.o_scales, a.o_rows, a.o_cols);
    go.x = a.attn_out;
    go.x_stride = static_cast<int64_t>(a.n_head) * a.head_dim;
    go.out = a.out;
    go.out_stride = a.n_embd;
    go.rows = a.rows;
    go.out_bf16 = a.output_bf16;
    return launch_gemm(stream, go);
}

}  // namespace basalt::backend::arch::turing
