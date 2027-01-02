// src/models/qwen4exp/backend_ext_prompt.hpp - long prompt chunks' matrix products on packed weights.
//
// The weights stay quantized and the activations are rounded per 32-value block, so a product is integer dots
// (basalt/prefill/moe_mmq.hpp): to 8 bits for the routed experts, and for the dense products to 16 bits (two passes) or,
// where the model's outputs were measured to stay (PromptProductsArgs::dense8), to 8.  The rounding differs from gemm()'s;
// a row's result still does not depend on the others.  Two other stages of a chunk do take rows together: kPromptBlockRows.
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "oldgpu/gdn_chunk.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <numeric>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// A prompt divided at multiples of so many rows has the bits of the undivided one: the kernels that compute neighbouring
/// rows together begin their blocks at a call's first row.  A kernel that takes more rows together belongs in here.
inline constexpr int kPromptBlockRows = std::lcm(basalt::oldgpu::kGdnChunk, kPromptQsaRows);

/// Puts the current device's ops into the prompt arithmetic or back out of it: prompt products and prompt attention, or the
/// bits of single rows.  Off at first.
void prompt_arithmetic(bool on);
/// Whether they are in it.
bool prompt_arithmetic();
/// Whether they are in it and the GDN recurrence runs in chunks of 16 rows (oldgpu/gdn_chunk.hpp): the model asked
/// (PromptProductsArgs::gdn_chunks), the card has FP16 tensor cores and no card of the run lacks them (fp32 not set).
bool prompt_gdn_chunks();
/// The same for the hyper-connections' products on the FP16 tensor cores (backend_ext_hc_chunk.hpp, PromptProductsArgs::hc_cores).
bool prompt_hc_cores();
/// Whether those take tall tiles on this card (HcChunkArgs::tall).
bool prompt_hc_tall();
/// The FP16 values of these matrices of a read (hc_chunk_decode(); `inject` may be null), which further calls on `stream` find
/// again, or null where the read takes the matrices as they lie: before sm_80, for few rows, for another model's sizes.  They
/// are known by their addresses, so what lies there must not change before the next prompt_products_op().
const uint16_t* prompt_hc_half(cudaStream_t stream, const uint8_t* down, const uint8_t* inject, const uint8_t* up, int64_t hc, int64_t n_embd, int64_t lr,
                               int64_t rows);
/// The room of those values goes back to the card, with everything on it done: the run's pieces will be too short for them.
void prompt_drop_hc_half();
/// Whether a product of `rows` rows with the BF16 matrix runs on the FP16 tensor cores (backend_ext_bf16_cores.hpp,
/// PromptProductsArgs::bf16_cores), and that product, a pure enqueue.
bool prompt_bf16_cores(const detail::MatView& w, const float* x, int64_t rows);
void prompt_bf16_product(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows);
/// Two of these products with the same rows in one launch, with their bits; false, and nothing enqueued, for matrices that do not share one.
bool prompt_bf16_two(cudaStream_t stream, const detail::MatView& w, const detail::MatView& w2, const float* x, float* out, float* out2, int64_t rows);

/// Whether prompt_product() takes this product now: the device is in the prompt arithmetic, prompt_products_op() readied it,
/// and the format, the matrix and the row count suit it.
bool prompt_covers(const detail::MatView& w, int64_t rows);

/// Whether hc_read's two products of the normed rows run as one: the inject matrix lies behind the down matrix in the same form.
bool prompt_hc_in_one(const detail::MatView& down, const detail::MatView& inject, int64_t rows);

/// out[rows][w.rows] = x[rows][w.cols] * W^T for a product prompt_covers() names.  A pure enqueue on `stream`.
/// `before` as gemm()'s.
backend::Result prompt_product(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows,
                               const detail::MatView* before);

/// The last step of a GDN layer and of the shared expert's rows, straight into the codes of the product with `w`, whose rows they
/// are: false, and nothing enqueued, where that product takes FP32 rows or codes of another kind.  Else prompt_rounded_product()
/// has the bits of gemm() after gdn_close() or swiglu().
bool prompt_round_gdn(cudaStream_t stream, const detail::MatView& w, const float* y, const float* z, const float* norm_w, int64_t rows, bool gate_silu, float eps);
bool prompt_round_swiglu(cudaStream_t stream, const detail::MatView& w, const float* gate, const float* up, int64_t rows);
backend::Result prompt_rounded_product(cudaStream_t stream, const detail::MatView& w, float* out, int64_t rows);
/// The same steps in FP32 (backend_ext_kernels.cu): `heads` heads of 128 values, y = rms_norm(y) * norm_w * silu(z) or sigmoid(z), and
/// gate = silu(gate) * up of `total` values.
void gdn_close(cudaStream_t stream, float* y, const float* z, const float* norm_w, int64_t heads, bool gate_silu, float eps);
void swiglu(cudaStream_t stream, float* gate, const float* up, int64_t total);

/// Whether prompt_experts_op() takes experts of these formats and sizes on a card it is built for. MXFP8 rows need the FP16
/// tensor cores: `half_cores` where every card of the run has them (core::devices_tensor_cores()).
bool prompt_experts_cover(const RoutedExpertsPlan& plan, bool half_cores);
/// Whether prompt_experts_op() forms the hidden values of rounded rows (PromptExpertsArgs::rounded) in one kernel, straight into codes. It
/// then takes twice PromptProductsArgs::items: gate and up need no room.
bool prompt_experts_in_codes(const RoutedExpertsPlan& plan);

/// Whether hc_read() takes HcReadArgs::sum of a long chunk's rows.
bool prompt_hc_sums(const HcPlan& plan);

/// Copies a small table (4-byte words) from page-locked memory with a kernel: a copy on `stream` would queue in the
/// card's one host-to-device engine behind the experts on their way for the next layer.
backend::Result fetch_table(cudaStream_t stream, void* dst, const void* host, size_t bytes);

/// The two steps of prompt_experts_op that stay on the card when the CPU computes an expert's products with the card's
/// integers (oldgpu/prompt_host): rows `rows[0..n)` of x rounded for the gate and up products into `xq`, and gate and up
/// ([n][2 n_ff]) through the activation, rounded for the down product into `xq`.  `xq`, `rows` and `gate_up` may be
/// page-locked memory.  Pure enqueues on `stream`.
backend::Result prompt_round(cudaStream_t stream, const RoutedExpertsPlan& plan, const float* x, const int32_t* rows, int64_t n, void* xq);
backend::Result prompt_swiglu_round(cudaStream_t stream, const RoutedExpertsPlan& plan, const float* gate_up, int64_t n, void* xq);
/// Loads what a prompt chunk launches of backend_ext_kernels.cu, and of backend_ext_qsa.cu and backend_ext_qsa_select.cu for these K/V.
void load_block_kernels();
void load_qsa_kernels(QsaKvMode mode);

backend::Result prompt_products_op(backend::Device& device, const PromptProductsArgs& args);
backend::Result prompt_experts_op(backend::Device& device, const RoutedExpertsPlan& plan, const PromptExpertsArgs& args);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
