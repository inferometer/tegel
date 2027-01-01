// src/models/qwen4exp/backend_ext_prompt.cpp - see backend_ext_prompt.hpp.
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_bf16_cores.hpp"
#include "oldgpu/gdn_chunk.hpp"
#include "models/qwen4exp/backend_ext_gemm.hpp"
#include "models/qwen4exp/backend_ext_hc_chunk.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"

#include "basalt/core/device.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "backend/common/mx_gemm.hpp"
#include "oldgpu/row_experts.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

namespace mmq = basalt::prefill::mmq;
namespace mx = backend::mx;
using backend::QuantFormat;
using backend::Result;

/// The reads whose weights Products::hc_half holds: a layer's two, which take turns in the pieces of a chunk.
constexpr int kHcReads = 2;
/// Room for a read of the 35B-A3B, whose matrices are Q8_0 and Q6_K: 8.5 MB.
constexpr int64_t kHcHalves = hc_chunk_halves(4, 2048, 256);

/// What the products need on one device.
struct Products {
    std::unique_ptr<mmq::Context> context;
    void* activations = nullptr;   ///< quantized rows, or the FP16 rows of MXFP8 experts, which reach into `low`
    void* low = nullptr;           ///< behind them and as large: the low halves of a dense product's 16-bit codes
    size_t activation_bytes = 0;
    int32_t* spans = nullptr;      ///< {0, r} for r <= rows, the row bounds of a single matrix
    int32_t* identity = nullptr;   ///< i for i < the most rows of a launch
    PromptProductsArgs size;
    bool gdn_chunks = false;       ///< size.gdn_chunks on a card with FP16 tensor cores, when no card of the run lacks them
    bool hc_cores = false;         ///< size.hc_cores likewise
    bool hc_tall = false;          ///< hc_tall_tiles() of the card
    uint16_t* hc_half = nullptr;   ///< kHcReads reads' weights in FP16, kHcHalves each; null where no read takes them
    std::array<std::array<const uint8_t*, 3>, kHcReads> hc_held{};   ///< down, inject and up of each
    int hc_last = 0;               ///< the read used last
    cudaStream_t hc_stream = nullptr;  ///< where they were decoded: another stream takes the weights as they lie
    /// size.bf16_cores likewise, where `low` holds a BF16 product's partial sums: 8-bit rows leave it to them
    bool bf16_cores = false;

    ~Products() {
        for (void* p : {activations, static_cast<void*>(spans), static_cast<void*>(identity), static_cast<void*>(hc_half)})
            if (p != nullptr) (void) cudaFree(p);
    }
};

std::array<std::unique_ptr<Products>, 16>& all_products() {
    static std::array<std::unique_ptr<Products>, 16> all;
    return all;
}

/// The current device's place in the tables here, or -1.
int device_here() {
    int device = 0;
    return cudaGetDevice(&device) == cudaSuccess && device < 16 ? device : -1;
}

Products* products_here() {
    const int device = device_here();
    return device < 0 ? nullptr : all_products()[static_cast<size_t>(device)].get();
}

std::array<bool, 16> in_prompt_arithmetic{};

Result failed(cudaError_t e, const char* what) {
    return backend::error(std::string("qwen4exp extension: ") + what + ": " + cudaGetErrorString(e));
}

/// The quantized forms whose rows are whole 256-value steps, so no load runs past a row.
bool packed(QuantFormat f, int64_t cols) {
    return f != QuantFormat::Unknown && cols % 256 == 0 && mmq::supported(static_cast<int>(f)) && f != QuantFormat::MXFP8;
}

/// Loads the kernels a prompt chunk launches on this card.
void load_prompt(const Products& p) {
    const PromptProductsArgs& a = p.size;
    std::set<std::tuple<int, bool, bool>> done;   // the tiles go by the format and by whether the rows are a multiple of 128
    const auto tiles = [&](QuantFormat f, int64_t rows, bool experts) {
        const int type = static_cast<int>(f);
        if (!done.emplace(type, rows % 128 == 0, experts).second) return;
        const bool wide = !experts && !a.dense8;
        mmq::load(type, rows, experts, wide);
        // the activations' rounding, by one row of what the buffer holds
        const float* x = reinterpret_cast<const float*>(static_cast<const char*>(p.low) + p.activation_bytes / 2);
        mmq::quantize(x, nullptr, p.activations, type, 256, 256, 1, nullptr, wide ? p.low : nullptr);
        if (!experts && !wide) {
            mmq::quantize_swiglu(x, x, p.activations, type, 1, 256, nullptr);
            mmq::quantize_gated_norm(x, x, x, p.activations, type, 1, 4, true, 0.0f, nullptr);
        }
        if (experts) mmq::gather_q8(p.activations, 1, p.identity, p.low, 1, 256, nullptr);
        if (experts) mmq::swiglu_clamped_quantize(x, x, p.activations, type, 1, 256, 0.0f, nullptr, nullptr, true);
    };
    for (const auto& [f, rows] : a.matrices) {
        if (packed(f, 256) && mmq::fits(static_cast<int>(f), rows)) tiles(f, rows, false);
        else load_gemm(f);
    }
    for (const RoutedExpertsPlan& e : a.experts) {
        if (!prompt_experts_cover(e, false)) continue;   // the FP16 products of MXFP8 load at their first launch
        if (e.mixed()) tiles(e.gate(), e.n_ff, true);
        else if (prompt_experts_in_codes(e)) mmq::load_pair(static_cast<int>(e.gate_up_fmt));
        tiles(e.gate_up_fmt, e.mixed() ? e.n_ff : 2 * e.n_ff, true);
        tiles(e.down_fmt, e.n_embd, true);
    }
    load_block_kernels();
    if (p.gdn_chunks) basalt::oldgpu::load_gdn_chunk();
    if (p.bf16_cores) load_bf16_cores();
    load_qsa_kernels(a.kv_mode);
    load_prompt_qsa(a.kv_mode, core::device_tensor_cores() && !a.fp32, a.one_rounding);
}

}  // namespace

Result prompt_products_op(backend::Device&, const PromptProductsArgs& args) {
    int device = 0;
    if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return failed(e, "prompt products");
    if (device < 0 || device >= 16) return backend::error("qwen4exp extension: prompt products: device out of range");
    std::unique_ptr<Products>& here = all_products()[static_cast<size_t>(device)];
    here.reset();
    if (args.rows <= 0) return {};
    int major = 0, minor = 0;
    cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (e != cudaSuccess) return failed(e, "prompt products");
    if (10 * major + minor < mmq::kLeastCc) return backend::refused("qwen4exp extension: prompt products: not built for this card");

    auto p = std::make_unique<Products>();
    p->size = args;
    p->gdn_chunks = args.gdn_chunks && core::device_tensor_cores() && !args.fp32;
    p->hc_cores = args.hc_cores && core::device_tensor_cores() && !args.fp32;
    const int64_t most = std::max<int64_t>(args.rows, args.items);
    std::vector<int32_t> spans(2 * static_cast<size_t>(args.rows + 1), 0), identity(static_cast<size_t>(std::max<int64_t>(args.rows, 2 * args.items)));
    for (int32_t r = 0; r <= args.rows; ++r) spans[2 * static_cast<size_t>(r) + 1] = r;
    std::iota(identity.begin(), identity.end(), 0);
    p->activation_bytes = mmq::q8_bytes(most, args.cols);
    p->bf16_cores = args.bf16_cores && args.dense8 && core::device_tensor_cores() && !args.fp32 &&
                    static_cast<size_t>(args.rows) * kBf16WorkFloats * sizeof(float) <= p->activation_bytes;
    e = cudaMalloc(&p->activations, 2 * p->activation_bytes);
    if (e == cudaSuccess) p->low = static_cast<uint8_t*>(p->activations) + p->activation_bytes;
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&p->spans), spans.size() * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&p->identity), identity.size() * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemcpy(p->spans, spans.data(), spans.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(p->identity, identity.data(), identity.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return failed(e, "prompt products");
    const auto has = [&](QuantFormat f, int64_t rows) { return args.matrices.empty() || std::ranges::find(args.matrices, std::pair(f, rows)) != args.matrices.end(); };
    if (p->hc_cores && hc_half_tiles(major) && args.rows >= kHcHalfRows && has(QuantFormat::Q8_0, 256) && has(QuantFormat::Q6_K, 4 * 2048))
        e = cudaMalloc(reinterpret_cast<void**>(&p->hc_half), kHcReads * kHcHalves * sizeof(uint16_t));
    if (e == cudaSuccess && p->hc_cores) e = load_hc_chunk(p->hc_tall = hc_tall_tiles(major), p->hc_half != nullptr);
    if (e != cudaSuccess) return failed(e, "prompt products");
    p->context = std::make_unique<mmq::Context>();
    if (!args.matrices.empty()) load_prompt(*p);
    here = std::move(p);
    return {};
}

void prompt_arithmetic(bool on) {
    if (const int device = device_here(); device >= 0) in_prompt_arithmetic[static_cast<size_t>(device)] = on;
}

bool prompt_arithmetic() {
    const int device = device_here();
    return device >= 0 && in_prompt_arithmetic[static_cast<size_t>(device)];
}

bool prompt_gdn_chunks() {
    const Products* p = prompt_arithmetic() ? products_here() : nullptr;
    return p != nullptr && p->gdn_chunks;
}

bool prompt_hc_cores() {
    const Products* p = prompt_arithmetic() ? products_here() : nullptr;
    return p != nullptr && p->hc_cores;
}

bool prompt_hc_tall() {
    const Products* p = products_here();
    return p != nullptr && p->hc_tall;
}

const uint16_t* prompt_hc_half(cudaStream_t stream, const uint8_t* down, const uint8_t* inject, const uint8_t* up, int64_t hc, int64_t n_embd, int64_t lr,
                               int64_t rows) {
    Products* p = prompt_arithmetic() ? products_here() : nullptr;
    if (p == nullptr || p->hc_half == nullptr || rows < kHcHalfRows || hc_chunk_halves(hc, n_embd, lr) > kHcHalves) return nullptr;
    if (p->hc_stream == nullptr) p->hc_stream = stream;
    if (p->hc_stream != stream) return nullptr;
    const std::array<const uint8_t*, 3> read{down, inject, up};
    const auto held = std::ranges::find(p->hc_held, read);
    const bool ready = held != p->hc_held.end();
    p->hc_last = ready ? static_cast<int>(held - p->hc_held.begin()) : (p->hc_last + 1) % kHcReads;
    uint16_t* const half = p->hc_half + p->hc_last * kHcHalves;
    if (!ready) {
        p->hc_held[static_cast<size_t>(p->hc_last)] = read;
        hc_chunk_decode(stream, down, inject, up, half, static_cast<int>(hc), static_cast<int>(n_embd), static_cast<int>(lr));
    }
    return half;
}

void prompt_drop_hc_half() {
    if (Products* p = products_here(); p != nullptr) (void) cudaFree(std::exchange(p->hc_half, nullptr));
}

bool prompt_bf16_cores(const detail::MatView& w, const float* x, int64_t rows) {
    const Products* p = prompt_arithmetic() ? products_here() : nullptr;
    return p != nullptr && p->bf16_cores && w.fmt == QuantFormat::BF16 && rows <= p->size.rows && bf16_cores_covers(w.rows, w.cols) &&
           w.row_bytes == 2 * w.cols && (reinterpret_cast<uintptr_t>(w.data) | reinterpret_cast<uintptr_t>(x)) % 16 == 0;
}

void prompt_bf16_product(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows) {
    bf16_cores_product(stream, {reinterpret_cast<const uint16_t*>(w.data), x, out, static_cast<float*>(products_here()->low), static_cast<int>(rows),
                                static_cast<int>(w.rows), static_cast<int>(w.cols)});
}

bool prompt_bf16_two(cudaStream_t stream, const detail::MatView& w, const detail::MatView& w2, const float* x, float* out, float* out2, int64_t rows) {
    if (!prompt_bf16_cores(w, x, rows) || !prompt_bf16_cores(w2, x, rows) || w.rows != w2.rows || w.cols != w2.cols || !bf16_cores_two_fit(w.rows, w.cols)) return false;
    bf16_cores_product(stream, {reinterpret_cast<const uint16_t*>(w.data), x, out, static_cast<float*>(products_here()->low), static_cast<int>(rows),
                                static_cast<int>(w.rows), static_cast<int>(w.cols), reinterpret_cast<const uint16_t*>(w2.data), out2});
    return true;
}

bool prompt_covers(const detail::MatView& w, int64_t rows) {
    const Products* p = prompt_arithmetic() ? products_here() : nullptr;
    return p != nullptr && rows <= p->size.rows && mmq::q8_bytes(rows, w.cols) <= p->activation_bytes &&
           packed(w.fmt, w.cols) &&
           w.row_bytes == math::row_bytes(w.fmt, w.cols) && mmq::fits(static_cast<int>(w.fmt), w.rows);
}

bool prompt_hc_in_one(const detail::MatView& down, const detail::MatView& inject, int64_t rows) {
    detail::MatView both = down;
    both.rows = down.rows + inject.rows;
    return inject.fmt == down.fmt && inject.cols == down.cols && inject.row_bytes == down.row_bytes &&
           static_cast<const uint8_t*>(inject.data) == static_cast<const uint8_t*>(down.data) + down.rows * down.row_bytes &&
           both.rows <= down.cols && prompt_covers(both, rows);   // hc_read keeps the outputs of both in rows of down.cols
}

Result prompt_product(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows,
                      const detail::MatView* before) {
    Products& p = *products_here();
    const int type = static_cast<int>(w.fmt);
    // the activations' layout goes by the weights' format, and formats of one layout round alike
    const bool kept = before != nullptr && prompt_covers(*before, rows) && before->cols == w.cols && mmq::activation_layout(static_cast<int>(before->fmt)) == mmq::activation_layout(type);
    if (!kept) mmq::quantize(x, nullptr, p.activations, type, w.cols, w.cols, rows, stream, p.size.dense8 ? nullptr : p.low);
    return prompt_rounded_product(stream, w, out, rows);
}

bool prompt_round_gdn(cudaStream_t stream, const detail::MatView& w, const float* y, const float* z, const float* norm_w, int64_t rows, bool gate_silu, float eps) {
    const Products* p = prompt_covers(w, rows) ? products_here() : nullptr;
    return p != nullptr && p->size.dense8 && mmq::quantize_gated_norm(y, z, norm_w, p->activations, static_cast<int>(w.fmt), rows, w.cols / 128, gate_silu, eps, stream);
}

bool prompt_round_swiglu(cudaStream_t stream, const detail::MatView& w, const float* gate, const float* up, int64_t rows) {
    const Products* p = prompt_covers(w, rows) ? products_here() : nullptr;
    return p != nullptr && p->size.dense8 && mmq::quantize_swiglu(gate, up, p->activations, static_cast<int>(w.fmt), rows, w.cols, stream);
}

Result prompt_rounded_product(cudaStream_t stream, const detail::MatView& w, float* out, int64_t rows) {
    Products& p = *products_here();
    const int type = static_cast<int>(w.fmt);
    mmq::Product m;
    m.w = w.data;
    m.type = type;
    m.w_rows = w.rows;
    m.w_cols = w.cols;
    m.expert_bytes = static_cast<size_t>(w.rows * w.row_bytes);
    m.n = 1;
    m.xq = p.activations;
    m.xq_low = p.size.dense8 ? nullptr : p.low;
    m.bounds = p.spans + 2 * rows;
    m.ids = p.identity;
    m.total_rows = m.max_rows = rows;
    m.dst = out;
    m.ld_dst = w.rows;
    p.context->run(m, stream);
    return {};
}

bool prompt_experts_cover(const RoutedExpertsPlan& plan, bool half_cores) {
    const auto takes = [&](QuantFormat f, int64_t rows, int64_t cols, int64_t step) {
        return f == QuantFormat::MXFP8 ? half_cores && cols % 128 == 0 : packed(f, step) && mmq::fits(static_cast<int>(f), rows);
    };
    // two types are two products, in integers both
    if (plan.mixed() && (plan.gate_up_fmt == QuantFormat::MXFP8 || !packed(plan.gate(), plan.n_embd) || !mmq::fits(static_cast<int>(plan.gate()), plan.n_ff))) return false;
    return takes(plan.gate_up_fmt, plan.mixed() ? plan.n_ff : 2 * plan.n_ff, plan.n_embd, plan.n_embd) && takes(plan.down_fmt, plan.n_embd, plan.n_ff, 256);
}

bool prompt_experts_in_codes(const RoutedExpertsPlan& plan) {
    const int gate_up = static_cast<int>(plan.gate_up_fmt), down = static_cast<int>(plan.down_fmt);
    return !plan.mixed() && basalt::oldgpu::scale_tail(gate_up, down) == 0 && mmq::pair_covers(gate_up, down, plan.n_embd, plan.n_ff, 1);
}

Result prompt_experts_op(backend::Device&, const RoutedExpertsPlan& plan, const PromptExpertsArgs& args) {
    if (args.n_items == 0) return {};
    Products* p = products_here();
    const int64_t F = plan.n_ff, N = plan.n_embd;
    const bool gu_half = plan.gate_up_fmt == QuantFormat::MXFP8, down_half = plan.down_fmt == QuantFormat::MXFP8;
    if (p == nullptr || !prompt_experts_cover(plan, (gu_half || down_half) && core::device_tensor_cores()))
        return backend::refused("qwen4exp extension: prompt_experts: not covered on this card");
    // gate and up rows and a down matrix of ordinary types: one kernel, from the chunk's codes to those of the hidden values
    // (twice the items fit: theirs reach into `low`, as the buffer has room for `items` rows of `cols` values twice)
    const bool pair = args.rounded != nullptr && args.n_experts <= mmq::kPairExperts && prompt_experts_in_codes(plan);
    if (args.n_items < 0 || args.n_items > (pair ? 2 : 1) * p->size.items || std::max(N, F) > p->size.cols || args.n_experts <= 0 ||
        args.max_rows <= 0)
        return backend::error("qwen4exp extension: prompt_experts: invalid sizes");
    const bool alike = !plan.mixed() || mmq::activation_layout(static_cast<int>(plan.gate())) == mmq::activation_layout(static_cast<int>(plan.gate_up_fmt));
    if ((args.x == nullptr && (args.rounded == nullptr || !alike)) || args.rows == nullptr || args.bounds == nullptr || args.gate_up == nullptr ||
        args.down == nullptr || args.out == nullptr || args.scratch.data == nullptr || (plan.mixed() && args.up == nullptr) || (gu_half && args.gate_up_parts == nullptr) || (down_half && args.down_parts == nullptr) ||
        (!pair && args.scratch.bytes < static_cast<uint64_t>(args.n_items * 2 * F) * sizeof(float)))
        return backend::error("qwen4exp extension: prompt_experts: null argument or scratch too small");
    const auto stream = static_cast<cudaStream_t>(args.stream.handle);
    float* gu = static_cast<float*>(args.scratch.data);
    const int gu_type = static_cast<int>(plan.gate_up_fmt), down_type = static_cast<int>(plan.down_fmt), items = static_cast<int>(args.n_items);
    auto* half = static_cast<uint16_t*>(p->activations);
    std::string err;
    const auto parts = [&](const void* of, int64_t rows, int64_t cols, float* out) {
        return mx::mxfp8_parts(stream, static_cast<const mx::Part*>(of), args.parts[0], args.parts[1], args.parts[2], static_cast<int>(rows), static_cast<int>(cols), half, p->identity, out,
                               static_cast<int>(rows), err);
    };

    mmq::Product m;
    m.n = args.n_experts;
    m.xq = p->activations;
    m.bounds = args.bounds;
    m.ids = p->identity;
    m.total_rows = args.n_items;
    m.max_rows = args.max_rows;

    if (pair) {
        mmq::Pair g;
        g.w_ptrs = args.gate_up;
        g.type = gu_type;
        g.down_type = down_type;
        g.w_cols = N;
        g.n_ff = F;
        g.n = args.n_experts;
        g.xq = args.rounded;
        g.xq_rows = args.x_rows;
        g.rows = args.rows;
        g.bounds = args.bounds;
        g.total_rows = args.n_items;
        g.out = p->activations;
        mmq::run_pair(g, stream);
    } else if (gu_half) {
        if (!mx::to_half(stream, args.x, args.rows, half, items, static_cast<int>(N), err) || !parts(args.gate_up_parts, 2 * F, N, gu)) return backend::error("qwen4exp extension: " + err);
    } else {
        m.w_rows = plan.mixed() ? F : 2 * F;
        m.w_cols = N;
        m.ld_dst = 2 * F;
        const auto product = [&](int type, const void* const* w, float* out) {
            m.type = type;
            m.expert_bytes = mmq::matrix_bytes(type, m.w_rows, N);
            m.w_ptrs = w;
            m.dst = out;
            p->context->run(m, stream);
        };
        const int gate_type = static_cast<int>(plan.gate());
        if (args.rounded != nullptr) mmq::gather_q8(args.rounded, args.x_rows, args.rows, p->activations, args.n_items, N, stream);
        else mmq::quantize(args.x, args.rows, p->activations, gate_type, N, N, args.n_items, stream);
        product(gate_type, args.gate_up, gu);
        if (plan.mixed()) {
            if (!alike) mmq::quantize(args.x, args.rows, p->activations, gu_type, N, N, args.n_items, stream);
            product(gu_type, args.up, gu + F);
        }
    }
    if (down_half) {
        if (!mx::swiglu_to_half(stream, gu, half, items, static_cast<int>(F), err) || !parts(args.down_parts, N, F, args.out)) return backend::error("qwen4exp extension: " + err);
        return {};
    }

    if (!pair) {
        mmq::ClampedTails scales;
        scales.ptrs = reinterpret_cast<const uint8_t* const*>(args.gate_up);
        scales.tail_off = mmq::matrix_bytes(gu_type, 2 * F, N) + mmq::matrix_bytes(down_type, N, F);
        scales.bounds = args.bounds;
        scales.n = args.n_experts;
        mmq::swiglu_clamped_quantize(gu, nullptr, p->activations, down_type, args.n_items, F, 0.0f, stream,
                                     basalt::oldgpu::scale_tail(gu_type, down_type) != 0 ? &scales : nullptr, true);
    }
    m.type = down_type;
    m.w_rows = N;
    m.w_cols = F;
    m.expert_bytes = mmq::matrix_bytes(down_type, N, F);
    m.w_ptrs = args.down;
    m.dst = args.out;
    m.ld_dst = N;
    p->context->run(m, stream);
    return {};
}

Result prompt_round(cudaStream_t stream, const RoutedExpertsPlan& plan, const float* x, const int32_t* rows, int64_t n, void* xq) {
    if (!prompt_experts_cover(plan, false)) return backend::refused("qwen4exp extension: prompt_round: not covered on this card");
    mmq::quantize(x, rows, xq, static_cast<int>(plan.gate_up_fmt), plan.n_embd, plan.n_embd, n, stream);
    return {};
}

Result prompt_swiglu_round(cudaStream_t stream, const RoutedExpertsPlan& plan, const float* gate_up, int64_t n, void* xq) {
    if (!prompt_experts_cover(plan, false) || basalt::oldgpu::scale_tail(static_cast<int>(plan.gate_up_fmt), static_cast<int>(plan.down_fmt)) != 0)
        return backend::refused("qwen4exp extension: prompt_swiglu_round: not covered on this card");
    mmq::swiglu_clamped_quantize(gate_up, nullptr, xq, static_cast<int>(plan.down_fmt), n, plan.n_ff, 0.0f, stream, nullptr, true);
    return {};
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
