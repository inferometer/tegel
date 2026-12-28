// src/oldgpu/picture_products.hpp - the vision encoder's products and attention without cuBLAS, on every card.
//
// BF16 products are mx::bf16_batch's: FP16 tensor cores on RTX cards (the activations, BF16 before, are exact in FP16),
// FP32 rows on GTX 10. The patch product is FP32. On a card without tensor cores the attention is FP32 too.
#pragma once

#include <cuda_runtime.h>

namespace basalt::oldgpu {

/// Every vision::CudaEncoder made after it takes its products here. For the current card's kind; before the first encoder.
void use_picture_products();

/// softmax(q k * scale) v of a tower's layer in FP32, for a card without FP16 tensor cores: vision's launch_attention.
/// q, k, v FP16 [16][n][head_dim padded to a multiple of 16], out BF16 [q_end - q_begin][16 * head_dim], the queries
/// [q_begin, q_end) over all n keys; head_dim 64 or 72; scale_log2 = scale * log2(e).
void picture_attention_fp32(const void* q, const void* k, const void* v, void* out, int n, int q_begin, int q_end, int head_dim,
                            float scale_log2, cudaStream_t s);

}  // namespace basalt::oldgpu
