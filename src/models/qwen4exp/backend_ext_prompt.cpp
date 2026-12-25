// src/models/qwen4exp/backend_ext_prompt.cpp - see backend_ext_prompt.hpp.
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_gemm.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"

#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

namespace mmq = basalt::prefill::mmq;
using backend::QuantFormat;
using backend::Result;

/// What the products need on one device.
struct Products {
    std::unique_ptr<mmq::Context> context;
    void* activations = nullptr;   ///< quantized rows
    void* low = nullptr;           ///< as large: the low halves of a dense product's 16-bit codes
    size_t activation_bytes = 0;
    int32_t* spans = nullptr;      ///< {0, r} for r <= rows, the row bounds of a single matrix
    int32_t* identity = nullptr;   ///< i for i < the most rows of a launch
    PromptProductsArgs size;

    ~Products() {
        for (void* p : {activations, low, static_cast<void*>(spans), static_cast<void*>(identity)})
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

/// Loads every kernel a prompt chunk launches on this card.
void load_prompt(const Products& p, int cc) {
    const PromptProductsArgs& a = p.size;
    std::set<std::tuple<int, bool, bool>> done;   // the tiles go by the format and by whether the rows are a multiple of 128
    const auto tiles = [&](QuantFormat f, int64_t rows, bool experts) {
        const int type = static_cast<int>(f);
        if (!done.emplace(type, rows % 128 == 0, experts).second) return;
        mmq::load(type, rows, experts, !experts);
        // the activations' rounding, by one row of what the buffer holds
        const float* x = reinterpret_cast<const float*>(static_cast<const char*>(p.low) + p.activation_bytes / 2);
        mmq::quantize(x, nullptr, p.activations, type, 256, 256, 1, nullptr, experts ? nullptr : p.low);
        if (experts) mmq::swiglu_clamped_quantize(x, x, p.activations, type, 1, 256, 0.0f, nullptr, nullptr, true);
    };
    for (const auto& [f, rows] : a.matrices) {
        if (packed(f, 256) && mmq::fits(static_cast<int>(f), rows)) tiles(f, rows, false);
        else load_gemm(f);
    }
    for (const RoutedExpertsPlan& e : a.experts) {
        if (!prompt_experts_cover(e)) continue;
        tiles(e.gate_up_fmt, 2 * e.n_ff, true);
        tiles(e.down_fmt, e.n_embd, true);
    }
    load_block_kernels();
    load_qsa_kernels(a.kv_mode);
    load_prompt_qsa(a.kv_mode, cc >= kTensorCoreCc && !a.fp32);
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
    const int64_t most = std::max<int64_t>(args.rows, args.items);
    std::vector<int32_t> spans(2 * static_cast<size_t>(args.rows + 1), 0), identity(static_cast<size_t>(most));
    for (int32_t r = 0; r <= args.rows; ++r) spans[2 * static_cast<size_t>(r) + 1] = r;
    for (int32_t i = 0; i < most; ++i) identity[static_cast<size_t>(i)] = i;
    p->activation_bytes = mmq::q8_bytes(most, args.cols);
    e = cudaMalloc(&p->activations, p->activation_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&p->low, p->activation_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&p->spans), spans.size() * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&p->identity), identity.size() * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemcpy(p->spans, spans.data(), spans.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(p->identity, identity.data(), identity.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return failed(e, "prompt products");
    p->context = std::make_unique<mmq::Context>();
    if (!args.matrices.empty()) load_prompt(*p, 10 * major + minor);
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

bool prompt_covers(const detail::MatView& w, int64_t rows) {
    const Products* p = prompt_arithmetic() ? products_here() : nullptr;
    return p != nullptr && rows <= p->size.rows && mmq::q8_bytes(rows, w.cols) <= p->activation_bytes &&
           packed(w.fmt, w.cols) &&
           w.row_bytes == math::row_bytes(w.fmt, w.cols) && mmq::fits(static_cast<int>(w.fmt), w.rows);
}

Result prompt_product(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows,
                      const detail::MatView* before) {
    Products& p = *products_here();
    const int type = static_cast<int>(w.fmt);
    // the activations' layout goes by the weights' format
    const bool kept = before != nullptr && prompt_covers(*before, rows) && before->fmt == w.fmt && before->cols == w.cols;
    if (!kept) mmq::quantize(x, nullptr, p.activations, type, w.cols, w.cols, rows, stream, p.low);
    mmq::Product m;
    m.w = w.data;
    m.type = type;
    m.w_rows = w.rows;
    m.w_cols = w.cols;
    m.expert_bytes = static_cast<size_t>(w.rows * w.row_bytes);
    m.n = 1;
    m.xq = p.activations;
    m.xq_low = p.low;
    m.bounds = p.spans + 2 * rows;
    m.ids = p.identity;
    m.total_rows = m.max_rows = rows;
    m.dst = out;
    m.ld_dst = w.rows;
    p.context->run(m, stream);
    return {};
}

bool prompt_experts_cover(const RoutedExpertsPlan& plan) {
    const int gate_up = static_cast<int>(plan.gate_up_fmt), down = static_cast<int>(plan.down_fmt);
    return packed(plan.gate_up_fmt, plan.n_embd) && packed(plan.down_fmt, 256) && mmq::fits(gate_up, 2 * plan.n_ff) &&
           mmq::fits(down, plan.n_embd);
}

Result prompt_experts_op(backend::Device&, const RoutedExpertsPlan& plan, const PromptExpertsArgs& args) {
    if (args.n_items == 0) return {};
    Products* p = products_here();
    const int64_t F = plan.n_ff, N = plan.n_embd;
    if (p == nullptr || !prompt_experts_cover(plan))
        return backend::refused("qwen4exp extension: prompt_experts: not covered on this card");
    if (args.n_items < 0 || args.n_items > p->size.items || std::max(N, F) > p->size.cols || args.n_experts <= 0 ||
        args.max_rows <= 0)
        return backend::error("qwen4exp extension: prompt_experts: invalid sizes");
    if (args.x == nullptr || args.rows == nullptr || args.bounds == nullptr || args.gate_up == nullptr ||
        args.down == nullptr || args.out == nullptr || args.scratch.data == nullptr ||
        args.scratch.bytes < static_cast<uint64_t>(args.n_items * 2 * F) * sizeof(float))
        return backend::error("qwen4exp extension: prompt_experts: null argument or scratch too small");
    void* stream = args.stream.handle;
    float* gu = static_cast<float*>(args.scratch.data);
    const int gu_type = static_cast<int>(plan.gate_up_fmt), down_type = static_cast<int>(plan.down_fmt);

    mmq::Product m;
    m.n = args.n_experts;
    m.xq = p->activations;
    m.bounds = args.bounds;
    m.ids = p->identity;
    m.total_rows = args.n_items;
    m.max_rows = args.max_rows;

    mmq::quantize(args.x, args.rows, p->activations, gu_type, N, N, args.n_items, stream);
    m.type = gu_type;
    m.w_rows = 2 * F;
    m.w_cols = N;
    m.expert_bytes = mmq::matrix_bytes(gu_type, 2 * F, N);
    m.w_ptrs = args.gate_up;
    m.dst = gu;
    m.ld_dst = 2 * F;
    p->context->run(m, stream);

    mmq::swiglu_clamped_quantize(gu, nullptr, p->activations, down_type, args.n_items, F, 0.0f, stream, nullptr, true);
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

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
