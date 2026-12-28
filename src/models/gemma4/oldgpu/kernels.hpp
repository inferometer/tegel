// src/models/gemma4/oldgpu/kernels.hpp - Gemma 4's own kernels for cards without FP8 tensor cores (sm_61, sm_75, sm_86):
// what joins a layer's products (the sandwich norms, GELU, the router's logits, the layer's end, the logit cap), and its
// attention with heads of 256 and 512 values in FP32: query and key norms, rotary positions on the pairs (i, i + hd / 2),
// a sliding window's ring, and the full layers whose keys are their values (one cache: K = rope(V * k_norm) is computed
// from V as a key is read and never stored).
//
// The formulas are Basalt's (include/basalt/models/gemma4/kernels.hpp, src/models/gemma4/kernels/*.cu, MIT); the kernels
// are new: FP32 only, no tensor cores, no cluster launch, no PDL. Every pointer is device memory, every call a pure
// enqueue on `stream`, and a row's bits do not depend on the rows beside it. The glue kernels and prepare() have host
// twins with the same bits (kernels_host.cpp); attend() and attend_chunk() are checked against a plain reference within a
// tolerance and against themselves for a row's bits in any call (kernels_parity.cpp).
#pragma once

#include "basalt/models/gemma4/kernels.hpp"
#include "oldgpu/gqa.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::gemma4::oldgpu {

using Rope = basalt::oldgpu::gqa::Rope;
/// A layer's FP16 cells [cap][n_kv][hd], position p in cell p % cap. A full layer whose keys are its values has `v` alone.
using Cells = basalt::oldgpu::gqa::Cells;

// ---- glue ---------------------------------------------------------------------------------------------------------------

/// out[r] = x[r] / sqrt(mean of x[r]^2 + eps) * w (w null: 1), rows of n values.
void norm_rows(const float* x, const float* w, int rows, int n, float eps, float* out, void* stream);
float* norm_rows_host(const float* x, const float* w, int rows, int n, float eps, float* out);

/// After the attention: x += rms(y) * w_post, then the three inputs of the feed-forward from the new x: for the dense MLP
/// rms(x) * ffn_norm, for the router rms(x), for the experts rms(x) * pre_ffw2. A null output is not written.
struct AfterAttention {
    float* x = nullptr;
    const float* y = nullptr;
    const float *w_post = nullptr, *ffn_norm = nullptr, *pre_ffw2 = nullptr;
    float *mlp_in = nullptr, *router_in = nullptr, *expert_in = nullptr;
    float eps = 1e-6f;
};
void after_attention(const AfterAttention& a, int rows, int n, void* stream);
void after_attention_host(const AfterAttention& a, int rows, int n);

/// out = gelu_tanh(gate) * up, `count` values (expert_math's GELU, the experts' own).
void gelu_mul(const float* gate, const float* up, int64_t count, float* out, void* stream);
void gelu_mul_host(const float* gate, const float* up, int64_t count, float* out);

/// out[r][e] = w[e] . x[r]: the router's logits, w [n_expert][n] in FP32, sums in row_math's order.
void router_logits(const float* w, const float* x, int rows, int n_expert, int n, float* out, void* stream);
void router_logits_host(const float* w, const float* x, int rows, int n_expert, int n, float* out);

/// The layer's end. With experts: m = rms(mlp) * n1 + rms(routed) * n2, else m = mlp; x = (x + rms(m) * n_post) * scalar[0];
/// then, where `next` is set, next = rms(x) * next_w: the next layer's attention input or the head's.
struct FfnEnd {
    float* x = nullptr;
    const float* mlp = nullptr;
    const float* routed = nullptr;       ///< [rows][n], the experts' weighted sum; null: a dense layer
    const float *n1 = nullptr, *n2 = nullptr, *n_post = nullptr;
    const float* scalar = nullptr;       ///< [1]
    const float* next_w = nullptr;
    float* next = nullptr;
    float eps = 1e-6f;
};
void ffn_end(const FfnEnd& f, int rows, int n, void* stream);
void ffn_end_host(const FfnEnd& f, int rows, int n);

/// x = cap * tanh(x / cap), `count` values.
void softcap_values(float* x, int64_t count, float cap, void* stream);
void softcap_values_host(float* x, int64_t count, float cap);

// ---- attention ----------------------------------------------------------------------------------------------------------

/// Rows at positions pos0 + r before their attention. Per head: the query through an RMS norm with q_norm and turned at the
/// row's position into q_out; in a window layer the key likewise with k_norm into the ring's K and the value through an
/// unweighted RMS norm into its V; in a layer whose keys are its values (sh.one) the key projection through the unweighted
/// norm into V alone. Cells are FP16, rounded to nearest.
struct Prepare {
    const float *q = nullptr, *k = nullptr, *v = nullptr;   ///< [rows][n_head * hd], [rows][n_kv * hd] twice; v unused with sh.one
    const float *q_norm = nullptr, *k_norm = nullptr;       ///< [hd]
    float eps = 1e-6f;
    int64_t pos0 = 0;
    int64_t turn_at = -1;          ///< every query turns at this position (a drafter's anchor); -1: at its own
    Rope rope;
    LayerShape sh;
    Cells kv;
    float* q_out = nullptr;        ///< [rows][n_head][hd]
    bool q_only = false;           ///< the queries alone: a drafter reading the model's caches
};
void prepare(const Prepare& p, int rows, void* stream);
/// The same on the host with the card's bits: cells and q_out in host memory.
void prepare_host(const Prepare& p, int rows);

/// Attention of rows at positions pos0 + r over the layer's cells (prepare() wrote them, these rows' included): a window
/// layer's positions (pos - window, pos], a full layer's [0, pos]; scores q . k unscaled, softmax and sums in FP32.
/// The keys lie in tiles of 256 on the grid of positions and the tiles in parts (row_math.hpp parts_of): a block takes one
/// part of one key head for the head's whole group of queries, a second kernel joins a row's parts in their order.
struct Attend {
    const float* q = nullptr;      ///< [rows][n_head][hd], prepared
    int64_t pos0 = 0;
    int64_t seen = -1;             ///< every row sees the keys up to here (a drafter's row: the position before its anchor); -1: up to its own
    const float* k_norm = nullptr; ///< sh.one: K = rope(V * k_norm)
    Rope rope;                     ///< sh.one: the keys' turns
    LayerShape sh;
    Cells kv;
    float* out = nullptr;          ///< [rows][n_head][hd]
};
/// The most parts a row of the call has, and the floats of scratch for `rows` rows of at most `parts` parts each (a
/// window layer's rows have up to 5, a full layer's up to 64 at any depth).
int attend_parts(const Attend& a, int rows);
size_t attend_scratch_floats(int rows, int n_head, int hd, int parts);
void attend(const Attend& a, int rows, float* scratch, void* stream);
/// A plain reference in double precision over cells in host memory: one softmax a head over all its keys.
void attend_reference(const Attend& a, int rows);

/// Whether the current card has the FP16 tensor cores attend_chunk() uses: RTX 20 and later.
bool attend_cores();
/// attend() for the rows of a prompt's chunk on FP16 tensor cores (attend_chunk.cu): a block takes 64 queries of a key
/// head of 256 values, or 32 of 512, and reads their keys once, where attend() reads them once a row. Queries, the keys a
/// full layer derives from its values and the softmax weights are rounded to FP16, the sums are FP32: other bits than
/// attend()'s, for long prompts only. No scratch. A row has the same bits beside any others; throws without the cores.
void attend_chunk(const Attend& a, int rows, void* stream);

/// Whether the shape has kernels here; else `why` says what is missing.
bool shape_known(const LayerShape& sh, const char*& why);

}  // namespace basalt::models::gemma4::oldgpu
