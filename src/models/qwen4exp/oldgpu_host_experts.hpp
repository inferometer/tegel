// src/models/qwen4exp/oldgpu_host_experts.hpp - experts of a long chunk that the CPU computes while the link brings others.
// The CPU repeats the card's integer products (oldgpu/prompt_host); the rounding before each product and the activation
// between them stay on the card, on a stream of their own and by launches that read and write page-locked memory: a copy
// would wait behind the experts on the link.  An item's output has the bits prompt_experts_op gives it.
#pragma once

#include "backend/common/cpu_expert_run.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "oldgpu/prompt_host.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {

class HostExperts {
public:
    struct Expert {
        const uint8_t* blob;   ///< in RAM: gate and up, then down
        int from, count;       ///< its items
    };
    struct Took {
        double cpu_us = 0.0, card_us = 0.0;   ///< the products, and the waits for the card's steps
    };

    /// Buffers for `items` items at a time; `h_out`: page-locked room for their outputs.
    cudaError_t open(int items, int64_t n_embd, int64_t n_ff, float* h_out) {
        namespace host = basalt::oldgpu::prompt_host;
        cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaMallocHost(&h_xq_, static_cast<size_t>(items * ((std::max(n_embd, n_ff) + 127) / 128) * host::kBlockBytes));
        if (e == cudaSuccess) e = cudaMallocHost(&h_gate_up_, static_cast<size_t>(items * 2 * n_ff) * sizeof(float));
        h_out_ = h_out;
        items_ = e == cudaSuccess ? items : 0;
        return e;
    }
    void close() {
        if (stream_ != nullptr) (void) cudaStreamDestroy(stream_);
        if (h_xq_ != nullptr) (void) cudaFreeHost(h_xq_);
        if (h_gate_up_ != nullptr) (void) cudaFreeHost(h_gate_up_);
        stream_ = nullptr, h_xq_ = h_gate_up_ = nullptr, items_ = 0;
    }
    /// The items it takes at a time; an expert of more stays with the card.
    int items() const { return items_; }

    /// out[item] = the expert's output for row rows[item] of x, for the items of `experts`, which follow each other from
    /// experts[0].from on; `d_rows` is the card's room for `h_rows`.  Returns when the outputs are on the card.
    /// `gate_up_bytes`: where an expert's down begins.  `threads`: as CpuExpertArgs::n_threads.
    backend::Result run(const backend_ext::RoutedExpertsPlan& plan, uint64_t gate_up_bytes, const float* x, const int32_t* h_rows,
                        int32_t* d_rows, const std::vector<Expert>& experts, float* out, int threads, Took& took) {
        namespace host = basalt::oldgpu::prompt_host;
        namespace cuda = backend_ext::cuda;
        const int64_t N = plan.n_embd, F = plan.n_ff;
        backend::Result r;
        const auto step = [&](const backend::Result& queued) {   // the card's, and the wait for it
            const auto t0 = std::chrono::steady_clock::now();
            if (r.ok()) r = queued;
            if (r.ok() && cudaStreamSynchronize(stream_) != cudaSuccess) r = backend::error("qwen4exp: experts on the CPU: the card's step failed");
            took.card_us += micros(t0);
            return r.ok();
        };
        for (size_t b = 0, end = 0; b < experts.size(); b = end) {
            int n = 0;
            for (end = b; end < experts.size() && (end == b || n + experts[end].count <= items_); ++end) n += experts[end].count;
            const int first = experts[b].from;
            const int64_t stride = n * host::kBlockBytes;
            const auto products = [&](bool down) {
                const auto t0 = std::chrono::steady_clock::now();
                backend::common::run_cpu_tasks(threads, static_cast<int>(end - b), [&](int i) {
                    const Expert& x = experts[b + static_cast<size_t>(i)];
                    const uint8_t* rows[kRowsAPass];
                    float* to[kRowsAPass];
                    for (int k = 0; k < x.count; k += kRowsAPass) {
                        const int count = std::min(kRowsAPass, x.count - k);
                        for (int r = 0; r < count; ++r) {
                            const int64_t item = x.from - first + k + r;
                            rows[r] = static_cast<const uint8_t*>(h_xq_) + item * host::kBlockBytes;
                            to[r] = down ? h_out_ + item * N : static_cast<float*>(h_gate_up_) + item * 2 * F;
                        }
                        if (down) (void) host::products(plan.down_fmt, x.blob + gate_up_bytes, N, F, rows, stride, count, to);
                        else (void) host::products(plan.gate_up_fmt, x.blob, 2 * F, N, rows, stride, count, to);
                    }
                });
                took.cpu_us += micros(t0);
            };
            r = cuda::fetch_table(stream_, d_rows + first, h_rows + first, static_cast<size_t>(n) * sizeof(int32_t));
            if (!step(cuda::prompt_round(stream_, plan, x, d_rows + first, n, h_xq_))) break;
            products(false);
            if (!step(cuda::prompt_swiglu_round(stream_, plan, static_cast<const float*>(h_gate_up_), n, h_xq_))) break;
            products(true);
            if (!step(cuda::fetch_table(stream_, out + static_cast<int64_t>(first) * N, h_out_, static_cast<size_t>(n * N) * sizeof(float)))) break;
        }
        return r;
    }

private:
    static constexpr int kRowsAPass = 32;   // rows of an expert in one pass over its weights

    static double micros(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    cudaStream_t stream_ = nullptr;
    void *h_xq_ = nullptr, *h_gate_up_ = nullptr;   // page-locked: the items' rows as the card rounds them, and gate and up
    float* h_out_ = nullptr;
    int items_ = 0;
};

}  // namespace basalt::models::qwen4exp::oldgpu
