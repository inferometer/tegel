// src/backend/arch/turing/cpu_expert.cpp - shared CPU expert bridge implementation for the Turing backend.
//
// The T0 CpuExpertOps contract lets models/main-card tiers execute routed experts on the host (8 GB cards stream
// experts over PCIe; the CPU pool is the fallback). This Turing-local implementation is a scalar correctness fallback
// using quant_math.hpp's host decoders over host pack blobs:
//   * x, out, ids, weights are HOST pointers (page-locked/anonymous RAM; the caller copies device rows if needed).
//   * gate_up blob per expert: fused [2*n_ff][n_embd] with gate rows [0,n_ff) then up rows [n_ff,2*n_ff).
//   * activation from CpuExpertPlan.flags bits 0..2 (static_cast<uint32_t>(ActivationKind), 0 = SwiGLU default;
//     GELU/GELUApprox/ReLU2/SiLU/Identity supported via tur_activation; no clamp/softcap fields in the plan).
//   * down blob per expert: [n_embd][n_ff].
//   * expert strides are bytes between experts (0: derived from geometry).
// A future optimization can route this through src/kernels/cpu/** AVX2/AVX-512 kernels without changing the OpTable.
#include "turing.hpp"

#include <algorithm>
#include <string>
#include <thread>
#include <vector>

namespace basalt::backend::arch::turing {
namespace {

float host_dot_row(QuantFormat fmt, const uint8_t* row, int64_t cols, const float* x) {
    int elems = 0, bytes = 0;
    if (!tur_format_geometry(fmt, elems, bytes)) return 0.0f;
    if (tur_format_is_element(fmt)) {
        float acc = 0.0f;
        for (int64_t j = 0; j < cols; ++j) {
            acc += tur_decode_elem(fmt, row + j * bytes, 0) * x[j];
        }
        return acc;
    }
    const int64_t nb = (cols + elems - 1) / elems;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row + b * bytes;
        const int64_t base = b * elems;
        for (int i = 0; i < elems; ++i) {
            const int64_t j = base + i;
            if (j >= cols) break;
            acc += tur_decode_elem(fmt, bp, i) * x[j];
        }
    }
    return acc;
}

Result cpu_expert_run(const CpuExpertArgs& args) {
    const CpuExpertPlan* plan = args.plan;
    if (plan == nullptr) return error("turing cpu_expert: null plan");
    if (args.x == nullptr || args.out == nullptr || args.ids == nullptr || args.rows <= 0) {
        return error("turing cpu_expert: null x/out/ids or invalid rows");
    }
    if (args.top_k <= 0) return error("turing cpu_expert: top_k must be positive");
    if (plan->n_embd <= 0 || plan->n_ff <= 0 || plan->n_expert <= 0) {
        return error("turing cpu_expert: invalid plan geometry");
    }
    const bool gated = plan->gated;
    if (plan->down_weights == nullptr) {
        return error("turing cpu_expert: host down weights are not populated");
    }
    const bool split_gated = gated && plan->gate_up_weights == nullptr;
    if (gated) {
        if (plan->gate_up_weights == nullptr &&
            (plan->gate_weights == nullptr || plan->up_weights == nullptr)) {
            return error("turing cpu_expert: gated plan needs gate_up_weights or gate_weights+up_weights");
        }
    } else {
        if (plan->up_weights == nullptr) {
            return error("turing cpu_expert: ungated plan needs up_weights (gate_up_weights is not used)");
        }
        if (plan->gate_up_weights != nullptr || plan->gate_weights != nullptr) {
            return error("turing cpu_expert: ungated plan must not carry gate/gate_up weights");
        }
    }
    if (!tur_format_is_supported(plan->gate_up_fmt) || !tur_format_is_supported(plan->down_fmt)) {
        return refused("turing cpu_expert: unsupported expert quant format");
    }
    const uint32_t act_code = (plan->flags >> kCpuExpertFlagActShift) & kCpuExpertFlagActMask;
    if (act_code > static_cast<uint32_t>(ActivationKind::Identity)) {
        return refused("turing cpu_expert: invalid activation flag " + std::to_string(act_code) +
                       " in CpuExpertPlan.flags bits 0..2");
    }
    const ActivationKind activation = static_cast<ActivationKind>(act_code);
    if (!gated && !tur_activation_ungated_supported(activation)) {
        return refused("turing cpu_expert: activation kind is gated-only and cannot run on ungated experts");
    }
    const int64_t gu_row_bytes = tur_format_row_bytes(plan->gate_up_fmt, plan->n_embd);
    const int64_t down_row_bytes = tur_format_row_bytes(plan->down_fmt, plan->n_ff);
    if (gu_row_bytes <= 0 || down_row_bytes <= 0) return error("turing cpu_expert: invalid block geometry");
    const int64_t up_matrix_bytes = static_cast<int64_t>(plan->n_ff) * gu_row_bytes;
    const int64_t gu_expert_bytes = 2 * up_matrix_bytes;
    const int64_t down_expert_bytes = static_cast<int64_t>(plan->n_embd) * down_row_bytes;
    const int64_t gu_stride = plan->gate_up_expert_stride > 0 ? plan->gate_up_expert_stride : gu_expert_bytes;
    const int64_t gate_stride = plan->gate_expert_stride > 0 ? plan->gate_expert_stride : up_matrix_bytes;
    const int64_t up_stride = plan->up_expert_stride > 0 ? plan->up_expert_stride : up_matrix_bytes;
    const int64_t down_stride = plan->down_expert_stride > 0 ? plan->down_expert_stride : down_expert_bytes;
    const uint8_t* gu_blob = static_cast<const uint8_t*>(plan->gate_up_weights);
    const uint8_t* gate_blob = static_cast<const uint8_t*>(plan->gate_weights);
    const uint8_t* up_blob = static_cast<const uint8_t*>(plan->up_weights);
    const uint8_t* down_blob = static_cast<const uint8_t*>(plan->down_weights);
    const int n_embd = plan->n_embd;
    const int n_ff = plan->n_ff;
    const int n_expert = plan->n_expert;
    const int top_k = args.top_k;
    const int start = args.expert_start;
    const int count = args.expert_count;
    const int rows = args.rows;

    int nthreads = args.n_threads > 0 ? args.n_threads : static_cast<int>(std::thread::hardware_concurrency());
    if (nthreads <= 0) nthreads = 1;
    if (nthreads > rows) nthreads = rows;

    auto work = [&](int tid) {
        std::vector<float> xrow(n_embd), orow(n_embd), ff(n_ff);
        for (int r = tid; r < rows; r += nthreads) {
            const float* xr = args.x + static_cast<int64_t>(r) * n_embd;
            for (int d = 0; d < n_embd; ++d) xrow[d] = xr[d];
            std::fill(orow.begin(), orow.end(), 0.0f);
            const int32_t* idr = args.ids + static_cast<int64_t>(r) * top_k;
            const float* wr = args.weights != nullptr ? args.weights + static_cast<int64_t>(r) * top_k : nullptr;
            for (int k = 0; k < top_k; ++k) {
                const int e = idr[k];
                if (e < 0 || e >= n_expert) continue;
                if (count > 0 && (e < start || e >= start + count)) continue;
                const float route_w = wr != nullptr ? wr[k] : 1.0f;
                if (route_w == 0.0f) continue;
                if (!gated) {
                    const uint8_t* up = up_blob + static_cast<int64_t>(e) * up_stride;
                    for (int f = 0; f < n_ff; ++f) {
                        const float u = host_dot_row(plan->gate_up_fmt, up + static_cast<int64_t>(f) * gu_row_bytes,
                                                     n_embd, xrow.data());
                        ff[f] = tur_activation_ungated(activation, u, 0.0f);
                    }
                } else if (!split_gated) {
                    const uint8_t* gu = gu_blob + static_cast<int64_t>(e) * gu_stride;
                    for (int f = 0; f < n_ff; ++f) {
                        const float g = host_dot_row(plan->gate_up_fmt,
                                                     gu + static_cast<int64_t>(f) * gu_row_bytes, n_embd,
                                                     xrow.data());
                        const float u = host_dot_row(plan->gate_up_fmt,
                                                     gu + static_cast<int64_t>(n_ff + f) * gu_row_bytes, n_embd,
                                                     xrow.data());
                        ff[f] = tur_activation(activation, g, u, 0.0f);
                    }
                } else {
                    const uint8_t* gate = gate_blob + static_cast<int64_t>(e) * gate_stride;
                    const uint8_t* up = up_blob + static_cast<int64_t>(e) * up_stride;
                    for (int f = 0; f < n_ff; ++f) {
                        const float g = host_dot_row(plan->gate_up_fmt,
                                                     gate + static_cast<int64_t>(f) * gu_row_bytes, n_embd,
                                                     xrow.data());
                        const float u = host_dot_row(plan->gate_up_fmt,
                                                     up + static_cast<int64_t>(f) * gu_row_bytes, n_embd,
                                                     xrow.data());
                        ff[f] = tur_activation(activation, g, u, 0.0f);
                    }
                }
                const uint8_t* dn = down_blob + static_cast<int64_t>(e) * down_stride;
                for (int d = 0; d < n_embd; ++d) {
                    const float v = host_dot_row(plan->down_fmt, dn + static_cast<int64_t>(d) * down_row_bytes, n_ff,
                                                 ff.data());
                    orow[d] += route_w * v;
                }
            }
            float* outr = args.out + static_cast<int64_t>(r) * n_embd;
            for (int d = 0; d < n_embd; ++d) outr[d] = orow[d];
        }
    };

    if (nthreads <= 1) {
        work(0);
        return {};
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) threads.emplace_back(work, t);
    for (auto& th : threads) th.join();
    return {};
}

}  // namespace

Result cpu_expert_decode_op(Device& /*device*/, const CpuExpertArgs& args) { return cpu_expert_run(args); }
Result cpu_expert_prompt_op(Device& /*device*/, const CpuExpertArgs& args) { return cpu_expert_run(args); }

}  // namespace basalt::backend::arch::turing
