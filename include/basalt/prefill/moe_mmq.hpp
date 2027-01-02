// include/basalt/prefill/moe_mmq.hpp - prompt-speed plan step 2b: the prompt path's experts through llama.cpp's MMQ
// kernels (ggml-cuda mmq.cuh, MIT): the weights stay quantized and the activations are rounded to q8_1, the
// products run on int8 tensor cores, or on dp4a before them.  The dequantize-to-FP16 + cuBLAS path wrote ~10 MB of FP16 per expert and
// multiplied in FP16; this reads the ~1.4-2 MB expert once.  A group of experts is gathered into one buffer
// (`gather_*`, one launch per expert as its blob arrives) and multiplied in one launch per product.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mmq {

/// The least compute capability the kernels are built for, major * 10 + minor.
constexpr int kLeastCc = 60;

/// This build has the MMQ path (the ggml sources were available to the build).
bool built();
/// MMQ covers this ggml type (the i-quants, Q2_0, NVFP4, MXFP4, the K-quants Q2_K to Q6_K, and Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0), and
/// MXFP8 (type 46) on prefill/moe_mxfp8.hpp's FP8 block-scaled GEMM: its activations are MXFP8 planes in the same buffers.
bool supported(int ggml_type);
/// `supported`, and on every visible GPU llama.cpp's MMQ has a tile for this type and a weight matrix of
/// `w_rows` rows that fits the card's shared memory - the same test its tile choice makes, which aborts the process
/// ("J_best=0") when nothing fits.  false (said once per type) keeps that product on the non-MMQ path.
bool fits(int ggml_type, int64_t w_rows);
/// Bytes of one expert's gate+up ([2*n_ff, n_embd]) or down ([n_embd, n_ff]) weights in `ggml_type`.
size_t matrix_bytes(int ggml_type, int64_t rows, int64_t cols);
/// Bytes MMQ reads past the end of a matrix of `cols` columns in `ggml_type`: its tile loads step along a row 256 values
/// at a time, so the last row of a matrix whose rows are not a multiple of 256 values is read on to the next multiple
/// (the activations there are zeros, so the products are unchanged).  A buffer MMQ reads a matrix from in place needs
/// this many readable bytes after it, zeroed (a stray scale there could be a NaN, and NaN times zero is NaN).
size_t read_past_bytes(int ggml_type, int64_t cols);
/// Whether the rows rounded for this type keep the sum of every 16 or 32 values, in FP16: a sum above 65504 is cut there.
bool keeps_sums(int ggml_type);
/// A group buffer's slot for one expert's gate and up rows ([n_ff, n_embd] of `gate_type`, then of `up_type`):
/// matrix_bytes of the [2 n_ff, n_embd] matrix when the types agree; otherwise rounded up to whole blocks of both
/// types and 16 bytes, so the gate product and the up product each step from expert to expert in whole blocks.
size_t gu_slot_bytes(int gate_type, int up_type, int64_t n_ff, int64_t n_embd);
/// Bytes of `rows` activation rows of `cols` values quantized for MMQ (the row padded to 512 values).
size_t q8_bytes(int64_t rows, int64_t cols);
/// The quantized blocks of one row of `cols` values; a buffer of R rows holds block k of row r at block k R + r.
int64_t q8_blocks(int64_t cols);

/// Which form of activations a type's products read: rows quantized for one type serve every type of the same form.
int activation_layout(int ggml_type);

/// q8_1 activations for MMQ against weights of `ggml_type`: row i of the output is row ids[i] of x (or row i when
/// ids is null); `x` has `ld` floats per row.  With `xq_low` the codes have 16 bits, 256 times
/// finer: xq takes their high halves and xq_low, as large, the low ones, for Product::xq_low (not for Q2_K and MXFP8).
/// With `relu2` the values rounded are max(x, 0)^2, x staying as it is (8-bit codes, not for MXFP8).
void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld, int64_t rows,
              void* stream, void* xq_low = nullptr, bool relu2 = false);

/// Rows that a stage computes, straight into the 8-bit codes quantize() makes of them: the same bytes, without a pass through
/// memory in FP32. False, and nothing launched, for the types whose rows these kernels do not round (Q2_K, MXFP8).
/// silu(gate) * up of [rows][cols] each, cols a multiple of 4:
bool quantize_swiglu(const float* gate, const float* up, void* xq, int ggml_type, int64_t rows, int64_t cols, void* stream);
/// y of [rows][heads][128]: a head over the root of its mean square, times norm_w [128], times silu(z) or sigmoid(z); false too
/// where `heads` is no multiple of 4:
bool quantize_gated_norm(const float* y, const float* z, const float* norm_w, void* xq, int ggml_type, int64_t rows, int64_t heads,
                         bool gate_silu, float eps, void* stream);

/// Rows ids[0..rows) of `xq` (`src_rows` rows quantized for MMQ, `cols` values each) into `dst` as `rows` rows: the same
/// bytes `quantize` writes when given those ids.
void gather_q8(const void* xq, int64_t src_rows, const int32_t* ids, void* dst, int64_t rows, int64_t cols, void* stream);

/// One launch over n experts whose weights lie `expert_bytes` apart from `w`: for expert e, the activation rows
/// [bounds[e], bounds[e+1]) of `xq` (bounds on the device, n+1 entries) times its [w_rows, w_cols] matrix into
/// dst rows of the same indices (`ld_dst` floats apart, via `ids`: dst row = ids[row], an identity table works).
/// `total_rows`: the rows of xq; `max_rows`: the most rows one expert has (the launch grid).
struct Product {
    const void* w = nullptr;
    int type = -1;
    int64_t w_rows = 0, w_cols = 0;
    size_t expert_bytes = 0;
    int n = 0;
    const void* xq = nullptr;
    /// Optional low halves of xq's codes: the product then takes 16-bit activations (old-GPU builds, without `w_ptrs`).
    const void* xq_low = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    int64_t total_rows = 0, max_rows = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    /// The rows MMQ sizes its tile against (it takes its smallest tile of at least this many); 0: max_rows.
    int64_t opt_rows = 0;
    /// Optional device array of `n` weight matrix pointers (one per expert); when set, overrides `w` + `expert_bytes`.
    const void* const* w_ptrs = nullptr;
};

/// Optional per-expert NVFP4 FP32 scale tails {s_gate, s_up, s_down, 0} for `swiglu_clamped_quantize`.
struct ClampedTails {
    const uint8_t* const* ptrs = nullptr;
    const uint8_t* blobs = nullptr;
    size_t stride = 0, tail_off = 0;
    const int32_t* bounds = nullptr;
    int n = 0;
};

/// Fused clamped SwiGLU + q8_1 MMQ quantization (requires `n_ff % 4 == 0`): if `up == nullptr`, `gate` is split
/// [rows][2 * n_ff] (gate then up); otherwise `gate` and `up` are separate [rows][n_ff] matrices. Output `xq` is
/// quantized for weights of `d_type`. Set `exact_exp = true` for IEEE `expf` (and unclamped when `limit <= 0`).
void swiglu_clamped_quantize(const float* gate, const float* up, void* xq, int d_type, int64_t rows, int64_t n_ff,
                             float limit, void* stream, const ClampedTails* tails = nullptr, bool exact_exp = false);

/// The gate and up products of n experts and the exact SwiGLU between them and the down product, in one kernel: row i of `out` gets
/// row rows[i] of `xq` (`xq_rows` rows quantized for `type`) times its expert's [2 n_ff, w_cols] matrix, gated and quantized for
/// `down_type` - the bytes gather_q8, Context::run and swiglu_clamped_quantize (no limit, exact_exp) leave.
struct Pair {
    const void* const* w_ptrs = nullptr;   // as Product's
    int type = -1, down_type = -1;
    int64_t w_cols = 0, n_ff = 0;
    int n = 0;
    const void* xq = nullptr;
    int64_t xq_rows = 0;
    const int32_t* rows = nullptr;
    const int32_t* bounds = nullptr;
    int64_t total_rows = 0;
    void* out = nullptr;
};
constexpr int kPairExperts = 256;   // the most of one launch
/// Whether run_pair takes these on the current device, which needs int8 tensor cores: not the types with scales of their own behind an expert (NVFP4, MXFP8), nor more than 256 experts,
/// nor hidden values that leave a block of 128 codes half full.
bool pair_covers(int type, int down_type, int64_t w_cols, int64_t n_ff, int n);
void run_pair(const Pair& p, void* stream);
/// Readies its kernel for `type` on the current device, as load().
void load_pair(int type);

/// Readies on the current device every tile `Context::run` may launch for weights of `ggml_type` with `w_rows` rows (its
/// kernels loaded, their shared memory limit raised): done at a tile's first launch, that waits for the copies queued on
/// the card. Set `pointer_weights` when the prompt path can launch products using per-expert pointers as well, and `wide`
/// for products with Product::xq_low.
void load(int ggml_type, int64_t w_rows, bool pointer_weights = false, bool wide = false);

/// The most matrices one MXFP8 product takes.
constexpr int kMxfp8Experts = 1024;

/// The launch context (llama.cpp's MMQ keeps a small scratch pool for its stream-k fixup).  One per prompt path.
class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    void run(const Product& p, void* stream);

private:
    void* ctx_ = nullptr;
    void* blk_off_ = nullptr;   // MXFP8 products' block plan (kMxfp8Experts + 1 entries)
};

/// A GGUF-native expert (gate at `gate`, up at `up`, down at `down`, each its GGUF rows) into a group buffer's
/// slot: gate rows then up rows at `gu_dst`, down at `d_dst`.  `tail` (NVFP4: the blob's 16-byte FP32 scale tail
/// {s_gate, s_up, s_down, 0}) is copied to `tail_dst` when both are given.  `gate_bytes` of gate rows; `up_bytes` of
/// up rows (0: as many as the gate's).
void gather_native(const void* gate, const void* up, size_t gate_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream, const void* tail = nullptr, void* tail_dst = nullptr,
                   size_t up_bytes = 0);
/// gather_native for an MMQ group's experts [first, n) in ONE launch: expert q's blob (`blob[q]`; gate at +0, up at
/// +up_off, down at +down_off) to gu_dst + q * gu_stride and d_dst + q * d_stride - the same bytes as one gather_native
/// each.  Every pointer, offset and size 16-byte aligned (false otherwise: nothing launched, gather one at a time).
/// With `tail_dst`, expert q's 16-byte scale tail (at +tail_off in its blob) goes to tail_dst + 16 q.
constexpr int kGatherGroupMax = 16;
struct GatherGroup {
    const uint8_t* blob[kGatherGroupMax] = {};
    int first = 0, n = 0;
};
bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gate_bytes, size_t down_off, size_t d_bytes,
                         void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride, void* stream,
                         size_t tail_off = 0, void* tail_dst = nullptr, size_t up_bytes = 0);
/// The MMQ group's experts [first, n) read in place (Product::w_ptrs): expert q's gate matrix pointer to ptrs[q], its up
/// matrix's (+up_off) to ptrs[kGatherGroupMax + q] and its down matrix's (+down_off) to ptrs[2 kGatherGroupMax + q], in ONE
/// launch.  With `tail_dst`, expert q's 16-byte scale tail (at +tail_off in its blob) goes to tail_dst + 16 q.
void point_group(const GatherGroup& g, size_t up_off, size_t down_off, const void** ptrs, void* stream,
                 size_t tail_off = 0, void* tail_dst = nullptr);
/// A the engine-pack Q2_0 expert blob (codes and fp16 scales in separate planes, gate/up rows interleaved) into GGUF
/// Q2_0 blocks: gate/up [1280, 2560] at `gu_dst` (rows stay interleaved), down [2560, 640] at `d_dst`.  Same values.
void gather_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream);

/// h[r, k] = silu(gate) * up of GU rows [2 n_ff wide]: interleaved (gate 2k, up 2k+1: the the engine pack) or split
/// (gate k, up n_ff + k: GGUF).  FP32 out (the down product's quantizer reads floats).  NVFP4: `tail` holds the
/// group's {s_gate, s_up, s_down, 0} per expert and `bounds` its n + 1 row bounds (relative to these rows); then
/// h = silu(s_gate g) * (s_up u) * s_down, so the down product's output carries s_down (q8_1 keeps an fp32 scale
/// per 32 values, so the scaled H rounds to the same codes up to fp32 rounding of that scale).
/// `form`: the softcapped SwiGLU of NativeExpertLayout (gate_softcap and up_softcap > 0: h = gate_softcap tanh(g /
/// gate_softcap) sigmoid(g) up_softcap tanh(u / up_softcap) of the tail-scaled g and u, the native kernels' expression,
/// then the s_down factor), each row's expert for the tail (`row_expert`, in place of a search of `bounds`), and the
/// bytes from one expert's tail to the next (`tail_stride`, 0: 16, packed), so the tails can be read in the blobs.
struct SwigluForm {
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    const int32_t* row_expert = nullptr;
    size_t tail_stride = 0;
    // A mixed expert stores the full tail, but only the scaled projections consume their entries.
    bool scale_gu = true, scale_down = true;
};
void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream,
            const float* tail = nullptr, const int32_t* bounds = nullptr, int n = 0, const SwigluForm& form = {});

/// dst[i] = i for i < n (the identity row map MMQ's MoE mode writes through).
void iota(int32_t* dst, int64_t n, void* stream);

}  // namespace basalt::prefill::mmq
