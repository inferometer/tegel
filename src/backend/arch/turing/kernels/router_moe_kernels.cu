// src/backend/arch/turing/kernels/router_moe_kernels.cu - Turing (sm_75) router top-k and routed MoE expert kernels.
// Generic warp-dot fallback over the software-decodable formats; sm_75-safe shuffle math only (no cp.async, TMA,
// clusters or BF16/FP8/FP4 hardware). Donor Turing MoE tiles (Wixely/Basalt-Turing turing/nvfp4_prompt.cu,
// hicaonmb/basalt-turing moe_mma.cuh) are candidates for a later extension/fast path.
#include "../turing.hpp"

#include "cvt_turing.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::turing {
namespace {

struct RouterDev {
    const uint8_t* w;
    QuantFormat fmt;
    int64_t row_bytes;
    int block_elems;
    int block_bytes;
    int64_t nblocks;
    bool element;
    bool row_scales_fmt;
    const float* scales;
    int64_t n_embd;
    int64_t n_expert;
    int top_k;
    RouterScore score;
    bool normalize;
    float routed_scale;
    float softcap;
    const float* bias;
    uint32_t route_flags;
    const float* x;
    int64_t x_stride;
    float* logits;
    float* scores_work;
    int32_t* ids;
    float* weights;
    uint32_t* status;
    int rows;
};

__device__ __forceinline__ float warp_sum_down(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_bcast(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_dot_row_raw(const uint8_t* row, QuantFormat fmt, int64_t cols, int block_elems,
                                                  int block_bytes, int64_t nblocks, bool element, const float* x,
                                                  int lane) {
    float acc = 0.0f;
    if (element) {
        for (int64_t j = lane; j < cols; j += 32) {
            const float wv = tur_decode_elem(fmt, row + j * block_bytes, 0);
            acc += wv * x[j];
        }
    } else {
        for (int64_t b = 0; b < nblocks; ++b) {
            const uint8_t* bp = row + b * block_bytes;
            const int64_t base = b * block_elems;
            for (int i = lane; i < block_elems; i += 32) {
                const int64_t j = base + i;
                if (j >= cols) break;
                acc += tur_decode_elem(fmt, bp, i) * x[j];
            }
        }
    }
    return acc;
}

__global__ void __launch_bounds__(128) router_topk_kernel(RouterDev r) {
    extern __shared__ float smem_scores[];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= r.rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xrow = r.x + static_cast<int64_t>(row) * r.x_stride;
    float* lrow = r.logits + static_cast<int64_t>(row) * r.n_expert;
    const bool selection_only = (r.route_flags & kRouteBiasSelectionOnly) != 0;

    // 1) Logits: each warp computes experts e = warp, warp+4, ... with a warp dot.
    for (int64_t e = warp; e < r.n_expert; e += 4) {
        const uint8_t* wrow = r.w + e * r.row_bytes;
        float s = warp_dot_row_raw(wrow, r.fmt, r.n_embd, r.block_elems, r.block_bytes, r.nblocks, r.element, xrow,
                                   lane);
        s = warp_sum_bcast(s);
        if (lane == 0) {
            float v = s;
            if (r.scales != nullptr) {
                if (r.row_scales_fmt)
                    v *= r.scales[e];
                else
                    v *= r.scales[0];
            }
            if (!selection_only && r.bias != nullptr) v += r.bias[e];
            lrow[e] = v;
        }
    }
    __syncthreads();

    float* work = r.scores_work != nullptr ? r.scores_work : smem_scores;
    // 2) Softcap + score transform into work.
    for (int64_t e = tid; e < r.n_expert; e += blockDim.x) {
        float v = lrow[e];
        if (r.softcap > 0.0f) v = r.softcap * tanhf(v / r.softcap);
        work[e] = v;
    }
    __syncthreads();
    __shared__ float red[128];
    if (r.score == RouterScore::Softmax) {
        float mx = -3.402823466e+38F;
        for (int64_t e = tid; e < r.n_expert; e += blockDim.x)
            if (work[e] > mx) mx = work[e];
        red[tid] = mx;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
            __syncthreads();
        }
        const float maxv = red[0];
        float sum = 0.0f;
        for (int64_t e = tid; e < r.n_expert; e += blockDim.x) {
            const float ex = expf(work[e] - maxv);
            work[e] = ex;
            sum += ex;
        }
        red[tid] = sum;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        const float inv = red[0] > 0.0f ? 1.0f / red[0] : 0.0f;
        for (int64_t e = tid; e < r.n_expert; e += blockDim.x) work[e] *= inv;
    } else {
        for (int64_t e = tid; e < r.n_expert; e += blockDim.x) work[e] = tur_router_score(r.score, work[e]);
    }
    __syncthreads();

    // 3) Deterministic top-k selection (lowest index on ties), matching tur_route_topk.
    if (tid == 0) {
        int32_t* idrow = r.ids + static_cast<int64_t>(row) * r.top_k;
        float* wrow_out = r.weights + static_cast<int64_t>(row) * r.top_k;
        bool bad = (r.route_flags & ~kRouteBiasSelectionOnly) != 0;
        // Reject any non-finite logit / score / bias / selection key before selecting (deterministic poison).
        for (int64_t e = 0; e < r.n_expert; ++e) {
            if (!tur_f32_finite(lrow[e]) || !tur_f32_finite(work[e])) bad = true;
            float key;
            if (!selection_only) {
                key = work[e];
            } else {
                if (r.bias != nullptr && !tur_f32_finite(r.bias[e])) bad = true;
                if (r.score == RouterScore::Softmax) {
                    float v = lrow[e];
                    if (r.softcap > 0.0f) v = r.softcap * tanhf(v / r.softcap);
                    key = v + (r.bias != nullptr ? r.bias[e] : 0.0f);
                } else {
                    key = work[e] + (r.bias != nullptr ? r.bias[e] : 0.0f);
                }
            }
            if (!tur_f32_finite(key)) bad = true;
        }
        float sum = 0.0f;
        if (!bad) {
            for (int k = 0; k < r.top_k; ++k) {
                int best = -1;
                float best_v = 0.0f;
                float best_w = 0.0f;
                for (int64_t e = 0; e < r.n_expert; ++e) {
                    bool taken = false;
                    for (int j = 0; j < k; ++j)
                        if (idrow[j] == static_cast<int32_t>(e)) {
                            taken = true;
                            break;
                        }
                    if (taken) continue;
                    float key;
                    if (!selection_only) {
                        key = work[e];
                    } else if (r.score == RouterScore::Softmax) {
                        float v = lrow[e];
                        if (r.softcap > 0.0f) v = r.softcap * tanhf(v / r.softcap);
                        key = v + (r.bias != nullptr ? r.bias[e] : 0.0f);
                    } else {
                        key = work[e] + (r.bias != nullptr ? r.bias[e] : 0.0f);
                    }
                    if (!tur_f32_finite(key)) bad = true;
                    if (best < 0 || key > best_v) {
                        best_v = key;
                        best = static_cast<int>(e);
                        best_w = work[e];
                    }
                }
                if (bad || best < 0 || !tur_f32_finite(best_w)) {
                    bad = true;
                    break;
                }
                idrow[k] = best;
                wrow_out[k] = best_w;
                sum += best_w;
            }
        }
        if (bad || (r.normalize && (!tur_f32_finite(sum) || !(sum > 0.0f)))) {
            for (int k = 0; k < r.top_k; ++k) {
                idrow[k] = -1;
                wrow_out[k] = 0.0f;
            }
            if (r.status != nullptr) r.status[row] = kRouterStatusDegenerate;
            return;
        }
        if (r.normalize) {
            for (int k = 0; k < r.top_k; ++k) wrow_out[k] /= sum;
        }
        for (int k = 0; k < r.top_k; ++k) {
            wrow_out[k] *= r.routed_scale;
            if (!tur_f32_finite(wrow_out[k])) bad = true;
        }
        if (bad) {
            for (int k = 0; k < r.top_k; ++k) {
                idrow[k] = -1;
                wrow_out[k] = 0.0f;
            }
            if (r.status != nullptr) r.status[row] = kRouterStatusDegenerate;
            return;
        }
        if (r.status != nullptr) r.status[row] = kRouterStatusOk;
    }
}

struct ExpertMatDev {
    const uint8_t* data;
    QuantFormat fmt;
    int64_t row_bytes;
    int64_t expert_stride;
    int block_elems;
    int block_bytes;
    int64_t nblocks;
    bool element;
};

struct MoeDev {
    int n_embd;
    int n_ff;
    int n_expert;
    int top_k;
    int rows;
    bool fused;
    bool gated;
    ExpertMatDev gate_up;
    ExpertMatDev gate;
    ExpertMatDev up;
    ExpertMatDev down;
    ActivationKind act;
    float clamp;
    float gate_softcap;
    float up_softcap;
    const float* x;
    int64_t x_stride;
    const int32_t* ids;
    const float* weights;
    float* out;
    int64_t out_stride;
    float* intermediate;
};

__device__ __forceinline__ float warp_dot_mat_row(const ExpertMatDev& m, const uint8_t* row_ptr, int64_t cols,
                                                  const float* x, int lane) {
    return warp_dot_row_raw(row_ptr, m.fmt, cols, m.block_elems, m.block_bytes, m.nblocks, m.element, x, lane);
}

__global__ void __launch_bounds__(256) moe_experts_kernel(MoeDev d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= d.rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const float* xrow = d.x + static_cast<int64_t>(row) * d.x_stride;
    float* inter = d.intermediate + static_cast<int64_t>(row) * d.n_ff;
    const int32_t* idrow = d.ids + static_cast<int64_t>(row) * d.top_k;
    const float* wrow = d.weights + static_cast<int64_t>(row) * d.top_k;

    for (int k = 0; k < d.top_k; ++k) {
        const int e = idrow[k];
        if (e < 0 || e >= d.n_expert) continue;
        const float route_w = wrow[k];
        for (int f = warp; f < d.n_ff; f += nwarps) {
            if (!d.gated) {
                // Ungated expert (e.g. Nemotron-H ReLU2): h = activation_single(up); no gate matrix is read.
                const uint8_t* urow = d.up.data + static_cast<int64_t>(e) * d.up.expert_stride +
                                      static_cast<int64_t>(f) * d.up.row_bytes;
                float uv = warp_dot_mat_row(d.up, urow, d.n_embd, xrow, lane);
                uv = warp_sum_bcast(uv);
                if (lane == 0) {
                    if (d.up_softcap > 0.0f) uv = d.up_softcap * tanhf(uv / d.up_softcap);
                    inter[f] = tur_activation_ungated(d.act, uv, d.clamp);
                }
                continue;
            }
            float gv, uv;
            if (d.fused) {
                const uint8_t* gubase = d.gate_up.data + static_cast<int64_t>(e) * d.gate_up.expert_stride;
                const uint8_t* grow = gubase + static_cast<int64_t>(f) * d.gate_up.row_bytes;
                const uint8_t* urow = gubase + static_cast<int64_t>(d.n_ff + f) * d.gate_up.row_bytes;
                gv = warp_dot_mat_row(d.gate_up, grow, d.n_embd, xrow, lane);
                uv = warp_dot_mat_row(d.gate_up, urow, d.n_embd, xrow, lane);
            } else {
                const uint8_t* grow = d.gate.data + static_cast<int64_t>(e) * d.gate.expert_stride +
                                      static_cast<int64_t>(f) * d.gate.row_bytes;
                const uint8_t* urow = d.up.data + static_cast<int64_t>(e) * d.up.expert_stride +
                                      static_cast<int64_t>(f) * d.up.row_bytes;
                gv = warp_dot_mat_row(d.gate, grow, d.n_embd, xrow, lane);
                uv = warp_dot_mat_row(d.up, urow, d.n_embd, xrow, lane);
            }
            gv = warp_sum_bcast(gv);
            uv = warp_sum_bcast(uv);
            if (lane == 0) {
                if (d.gate_softcap > 0.0f) gv = d.gate_softcap * tanhf(gv / d.gate_softcap);
                if (d.up_softcap > 0.0f) uv = d.up_softcap * tanhf(uv / d.up_softcap);
                inter[f] = tur_activation(d.act, gv, uv, d.clamp);
            }
        }
        __syncthreads();
        const uint8_t* down_base = d.down.data + static_cast<int64_t>(e) * d.down.expert_stride;
        for (int o = warp; o < d.n_embd; o += nwarps) {
            const uint8_t* orow = down_base + static_cast<int64_t>(o) * d.down.row_bytes;
            float s = warp_dot_mat_row(d.down, orow, d.n_ff, inter, lane);
            s = warp_sum_down(s);
            if (lane == 0) d.out[static_cast<int64_t>(row) * d.out_stride + o] += route_w * s;
        }
        __syncthreads();
    }
}

ExpertMatDev make_expert_dev(const ExpertMatLaunch& m, int64_t in_dim, int64_t rows) {
    ExpertMatDev d{};
    d.data = static_cast<const uint8_t*>(m.data);
    d.fmt = m.fmt;
    int elems = 0, bytes = 0;
    if (!tur_format_geometry(m.fmt, elems, bytes)) {
        // Role not used by this launch mode (e.g. gate_up in split/ungated expert kernels): leave inert, never divide
        // by a zero block geometry.
        d.block_elems = 1;
        d.block_bytes = 1;
        d.element = false;
        d.nblocks = 0;
        d.row_bytes = 0;
        d.expert_stride = 0;
        return d;
    }
    d.block_elems = elems;
    d.block_bytes = bytes;
    d.element = tur_format_is_element(m.fmt);
    d.nblocks = d.element ? 0 : (in_dim + elems - 1) / elems;
    d.row_bytes = m.row_bytes > 0 ? m.row_bytes : tur_format_row_bytes(m.fmt, in_dim);
    d.expert_stride = m.expert_stride > 0 ? m.expert_stride
                                          : tur_expert_default_stride(d.row_bytes, rows);
    return d;
}

}  // namespace

Result launch_router(void* stream, const RouterLaunchArgs& a) {
    if (a.weight == nullptr || a.x == nullptr || a.logits == nullptr || a.ids == nullptr || a.weights == nullptr) {
        return error("turing router: null weight/x/logits/ids/weights");
    }
    if (a.rows <= 0 || a.n_embd <= 0 || a.n_expert <= 0 || a.top_k <= 0 || a.top_k > a.n_expert) {
        return error("turing router: invalid geometry");
    }
    if ((a.route_flags & ~kRouteBiasSelectionOnly) != 0) {
        return error("turing router: unknown route_flags bits");
    }
    if (!tur_format_is_supported(a.fmt)) {
        return refused(std::string("turing router: unsupported weight format ") + quant_format_name(a.fmt));
    }
    int elems = 0, bytes = 0;
    if (!tur_format_geometry(a.fmt, elems, bytes)) return error("turing router: no block geometry");
    if (a.scores_work == nullptr && a.shared_scores_bytes < static_cast<uint64_t>(a.n_expert) * 4) {
        return error("turing router: scores workspace missing (need shared or scratch " +
                     std::to_string(static_cast<uint64_t>(a.n_expert) * 4) + " bytes)");
    }
    RouterDev r{};
    r.w = static_cast<const uint8_t*>(a.weight);
    r.fmt = a.fmt;
    r.row_bytes = a.row_bytes > 0 ? a.row_bytes : tur_format_row_bytes(a.fmt, a.n_embd);
    r.block_elems = elems;
    r.block_bytes = bytes;
    r.element = tur_format_is_element(a.fmt);
    r.nblocks = r.element ? 0 : (a.n_embd + elems - 1) / elems;
    r.row_scales_fmt = r.element && tur_format_uses_row_scales(a.fmt);
    r.scales = a.scales;
    r.n_embd = a.n_embd;
    r.n_expert = a.n_expert;
    r.top_k = a.top_k;
    r.score = a.score;
    r.normalize = a.normalize;
    r.routed_scale = a.routed_scale;
    r.softcap = a.softcap;
    r.bias = a.bias;
    r.route_flags = a.route_flags;
    r.x = a.x;
    r.x_stride = a.x_stride > 0 ? a.x_stride : a.n_embd;
    r.logits = a.logits;
    r.scores_work = a.scores_work;
    r.ids = a.ids;
    r.weights = a.weights;
    r.status = a.status;
    r.rows = a.rows;
    const size_t smem = a.scores_work != nullptr ? 0 : static_cast<size_t>(a.n_expert) * sizeof(float);
    if (smem > 48u * 1024u - 512u) return error("turing router: shared scores exceed 48 KiB");
    router_topk_kernel<<<static_cast<unsigned>(a.rows), 128, smem, static_cast<cudaStream_t>(stream)>>>(r);
    return check_launch(stream, "router");
}

Result launch_moe_experts(void* stream, const MoeExpertLaunchArgs& a) {
    if (a.x == nullptr || a.out == nullptr || a.ids == nullptr || a.weights == nullptr || a.intermediate == nullptr) {
        return error("turing moe: null x/out/ids/weights/intermediate");
    }
    if (a.rows <= 0 || a.n_embd <= 0 || a.n_ff <= 0 || a.n_expert <= 0 || a.top_k <= 0) {
        return error("turing moe: invalid geometry");
    }
    if (!a.gated) {
        if (a.gate_up.data != nullptr || a.gate.data != nullptr) {
            return error("turing moe: ungated experts must not carry gate/gate_up blobs");
        }
        if (a.gate_softcap != 0.0f) return error("turing moe: gate_softcap is invalid for ungated experts");
        if (!tur_activation_ungated_supported(a.act)) {
            return refused("turing moe: activation kind is gated-only and cannot run on ungated experts");
        }
        if (a.up.data == nullptr || !tur_format_is_supported(a.up.fmt)) {
            return refused("turing moe: ungated up blob missing or unsupported format");
        }
    } else if (a.fused_gate_up) {
        if (a.gate_up.data == nullptr || !tur_format_is_supported(a.gate_up.fmt)) {
            return refused("turing moe: fused gate_up blob missing or unsupported format");
        }
    } else if (a.gate.data == nullptr || a.up.data == nullptr || !tur_format_is_supported(a.gate.fmt) ||
               !tur_format_is_supported(a.up.fmt)) {
        return refused("turing moe: split gate/up blob missing or unsupported format");
    }
    if (a.down.data == nullptr || !tur_format_is_supported(a.down.fmt)) {
        return refused("turing moe: down blob missing or unsupported format");
    }
    // Expert I8/F8_E4M3 scale guard: this backend does not apply per-expert scales, so null scales plus an explicit
    // kWeightFlagUnitScale (carried in ExpertMatLaunch::unit_scale) is required and any separate scale pointer is refused.
    auto check_expert_scale = [&](const ExpertMatLaunch& m, const char* what) -> Result {
        if (m.data == nullptr || !tur_format_uses_row_scales(m.fmt)) return {};
        if (m.scales != nullptr) {
            return refused(std::string("turing moe: ") + what +
                           " I8/F8_E4M3 expert blob has separate scales; per-expert scales are not applied by this "
                           "backend (use a unit-scaled blob: null scales + kWeightFlagUnitScale)");
        }
        if (!m.unit_scale) {
            return refused(std::string("turing moe: ") + what +
                           " I8/F8_E4M3 expert blob uses null scales without kWeightFlagUnitScale (set the explicit "
                           "unit-scale flag on the expert view/layer)");
        }
        return {};
    };
    Result sr;
    if (!a.gated) {
        sr = check_expert_scale(a.up, "up");
        if (!sr.ok()) return sr;
        sr = check_expert_scale(a.down, "down");
        if (!sr.ok()) return sr;
    } else if (a.fused_gate_up) {
        sr = check_expert_scale(a.gate_up, "gate_up");
        if (!sr.ok()) return sr;
        sr = check_expert_scale(a.down, "down");
        if (!sr.ok()) return sr;
    } else {
        sr = check_expert_scale(a.gate, "gate");
        if (!sr.ok()) return sr;
        sr = check_expert_scale(a.up, "up");
        if (!sr.ok()) return sr;
        sr = check_expert_scale(a.down, "down");
        if (!sr.ok()) return sr;
    }
    MoeDev d{};
    d.n_embd = a.n_embd;
    d.n_ff = a.n_ff;
    d.n_expert = a.n_expert;
    d.top_k = a.top_k;
    d.rows = a.rows;
    d.fused = a.fused_gate_up;
    d.gated = a.gated;
    d.gate_up = make_expert_dev(a.gate_up, a.n_embd, 2 * static_cast<int64_t>(a.n_ff));
    d.gate = make_expert_dev(a.gate, a.n_embd, a.n_ff);
    d.up = make_expert_dev(a.up, a.n_embd, a.n_ff);
    d.down = make_expert_dev(a.down, a.n_ff, a.n_embd);
    if (!a.gated) {
        if (d.up.expert_stride <= 0) return error("turing moe: ungated up expert stride unresolved");
    } else if (a.fused_gate_up) {
        if (d.gate_up.expert_stride <= 0) return error("turing moe: fused gate_up expert stride unresolved");
    } else if (d.gate.expert_stride <= 0 || d.up.expert_stride <= 0) {
        return error("turing moe: split gate/up expert stride unresolved");
    }
    if (d.down.expert_stride <= 0) return error("turing moe: down expert stride unresolved");
    d.act = a.act;
    d.clamp = a.clamp;
    d.gate_softcap = a.gate_softcap;
    d.up_softcap = a.up_softcap;
    d.x = a.x;
    d.x_stride = a.x_stride > 0 ? a.x_stride : a.n_embd;
    d.ids = a.ids;
    d.weights = a.weights;
    d.out = a.out;
    d.out_stride = a.out_stride > 0 ? a.out_stride : a.n_embd;
    d.intermediate = a.intermediate;
    moe_experts_kernel<<<static_cast<unsigned>(a.rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(d);
    return check_launch(stream, "moe_experts");
}

}  // namespace basalt::backend::arch::turing
