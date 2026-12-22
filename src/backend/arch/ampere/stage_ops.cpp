// src/backend/arch/ampere/stage_ops.cpp - host stage callbacks, scratch sizing, and codec launch wrappers for the
// Ampere backend. Every callback validates the plan, requires device-resident weights (prepare/resolve_weight), sizes
// and partitions caller-provided device Scratch, and launches the kernels in kernels/*.cu on the given stream.
#include "ampere.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "../../common/cpu_bridge.hpp"
#include <cuda_runtime_api.h>

namespace basalt::backend::arch::ampere {
namespace {

Result weight_resident(const WeightPlan& w, const char* what) {
    if (w.data == nullptr) return error(std::string("ampere ") + what + ": weight data is null");
    const QuantFormat fmt = w.device_fmt != QuantFormat::Unknown ? w.device_fmt : w.source_fmt;
    if (!amp_format_is_supported(fmt)) {
        return refused(std::string("ampere ") + what + ": unsupported format " + quant_format_name(fmt));
    }
    if ((w.backend_tag & kWeightFlagDeviceResident) == 0) {
        return error(std::string("ampere ") + what +
                     ": weight is not device-resident (call codec resolve_weight or prepare_stage_plan first)");
    }
    if (amp_format_uses_row_scales(fmt) && w.scales == nullptr &&
        ((w.flags | w.backend_tag) & kWeightFlagUnitScale) == 0) {
        return refused(std::string("ampere ") + what + ": " + quant_format_name(fmt) +
                       " requires per-row scales (set kWeightFlagUnitScale for an explicit unit scale)");
    }
    return {};
}

/// Reads router per-row status words back to host, synchronises the stream and turns degenerate rows into a clear
/// Error. On a capturing stream the host readback is skipped (capture-safe; the device status buffer persists in
/// scratch or the caller-supplied buffer for post-replay inspection). Eager callers fail synchronously.
Result check_router_status_device(Device& device, void* stream, const uint32_t* status_dev, int rows,
                                  const char* what) {
    if (status_dev == nullptr || rows <= 0) return {};
    if (device.caps().device_index < 0) {
        return error(std::string(what) + ": router status readback needs a CUDA device");
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (st != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(st, &cap);
        if (ce != cudaSuccess) {
            return error(std::string(what) + ": cudaStreamIsCapturing failed: " + cudaGetErrorString(ce));
        }
        if (cap != cudaStreamCaptureStatusNone) {
            // Captured graph: never sync/copy to host inside capture; status stays in device memory for inspection.
            return {};
        }
    }
    std::vector<uint32_t> host(static_cast<size_t>(rows), kRouterStatusOk);
    const cudaError_t cp = cudaMemcpyAsync(host.data(), status_dev, static_cast<size_t>(rows) * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, st);
    if (cp != cudaSuccess) {
        return error(std::string(what) + ": router status D2H copy failed: " + cudaGetErrorString(cp));
    }
    const cudaError_t sy = cudaStreamSynchronize(st);
    if (sy != cudaSuccess) {
        return error(std::string(what) + ": router status stream sync failed: " + cudaGetErrorString(sy));
    }
    return amp_router_status_result(host.data(), rows, what);
}

QuantFormat weight_fmt(const WeightPlan& w) {
    return w.device_fmt != QuantFormat::Unknown ? w.device_fmt : w.source_fmt;
}

int64_t weight_row_bytes(const WeightPlan& w) {
    const int64_t rb = w.row_bytes > 0 ? w.row_bytes : amp_format_row_bytes(weight_fmt(w), w.cols);
    return rb;
}

Result fill_gemm_weight(const WeightPlan& w, const char* what, GemmLaunchArgs& g) {
    Result r = weight_resident(w, what);
    if (!r.ok()) return r;
    const QuantFormat fmt = weight_fmt(w);
    g.weight = w.data;
    g.fmt = fmt;
    g.row_bytes = weight_row_bytes(w);
    g.scales = static_cast<const float*>(w.scales);
    g.out_dim = w.rows;
    g.in_dim = w.cols;
    return {};
}

Result fill_attn_weight(const WeightPlan& w, const char* what, const void*& data, QuantFormat& fmt, int64_t& rb,
                        int64_t& rows, int64_t& cols, const float*& scales) {
    Result r = weight_resident(w, what);
    if (!r.ok()) return r;
    fmt = weight_fmt(w);
    data = w.data;
    rb = weight_row_bytes(w);
    rows = w.rows;
    cols = w.cols;
    scales = static_cast<const float*>(w.scales);
    return {};
}

// ---- FFN / shared-expert core -------------------------------------------------------------------------------

struct FfnSpec {
    int n_embd = 0;
    int n_ff = 0;
    const float* norm_w = nullptr;
    float eps = 1e-6f;
    bool fused = false;
    bool gated = true;                 // false: ungated up+down (single-input activation on up)
    const WeightPlan* gate_up = nullptr;
    const WeightPlan* gate = nullptr;
    const WeightPlan* up = nullptr;
    const WeightPlan* down = nullptr;
    const float* gate_bias = nullptr;
    const float* up_bias = nullptr;
    const float* down_bias = nullptr;
    ActivationKind act = ActivationKind::SwiGLU;
    float clamp = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    bool add_residual = true;
    bool output_bf16 = false;
};

uint64_t ffn_spec_scratch_bytes(const FfnSpec& s, int rows) {
    uint64_t off = 0;
    if (s.norm_w != nullptr) off += amp_align(static_cast<uint64_t>(rows) * s.n_embd * 4);
    off += amp_align(static_cast<uint64_t>(rows) * s.n_ff * 4);  // gate / intermediate h
    off += amp_align(static_cast<uint64_t>(rows) * s.n_ff * 4);  // up
    return off;
}

Result run_ffn_spec(const FfnSpec& s, const float* x, float* out, const float* residual, int rows, void* scratch_base,
                    uint64_t scratch_bytes, void* stream) {
    if (rows <= 0 || x == nullptr || out == nullptr || s.n_embd <= 0 || s.n_ff <= 0) {
        return error("ampere ffn: invalid rows/x/out/shape");
    }
    if (s.norm_w != nullptr && s.eps <= 0.0f) return error("ampere ffn: norm_w requires eps > 0");
    if (!s.gated) {
        if (!amp_activation_ungated_supported(s.act)) {
            return refused("ampere ffn: ungated block requires ReLU2/GELU/GELUApprox/SiLU/Identity activation");
        }
        if (s.gate_softcap != 0.0f) return error("ampere ffn: gate_softcap is invalid for an ungated block");
    }
    const uint64_t need = ffn_spec_scratch_bytes(s, rows);
    if (scratch_base == nullptr || scratch_bytes < need) {
        return error("ampere ffn: scratch too small (need " + std::to_string(need) + " bytes)");
    }
    uint8_t* p = static_cast<uint8_t*>(scratch_base);
    float* norm_buf = nullptr;
    if (s.norm_w != nullptr) {
        norm_buf = reinterpret_cast<float*>(p);
        p += amp_align(static_cast<uint64_t>(rows) * s.n_embd * 4);
    }
    float* gate_buf = reinterpret_cast<float*>(p);
    p += amp_align(static_cast<uint64_t>(rows) * s.n_ff * 4);
    float* up_buf = reinterpret_cast<float*>(p);

    const float* in = x;
    if (s.norm_w != nullptr) {
        NormLaunchArgs n;
        n.x = x;
        n.weight = s.norm_w;
        n.out = norm_buf;
        n.rows = rows;
        n.cols = s.n_embd;
        n.x_stride = s.n_embd;
        n.out_stride = s.n_embd;
        n.eps = s.eps;
        Result r = launch_rmsnorm(stream, n);
        if (!r.ok()) return r;
        in = norm_buf;
    }

    GemmLaunchArgs gg;
    if (!s.gated) {
        if (s.up == nullptr) return error("ampere ffn: ungated spec has no up weight");
        Result r = fill_gemm_weight(*s.up, "ffn up", gg);
        if (!r.ok()) return r;
        gg.x = in;
        gg.x_stride = s.n_embd;
        gg.out = gate_buf;
        gg.out_stride = s.n_ff;
        gg.rows = rows;
        gg.bias = s.up_bias;
        r = launch_gemm(stream, gg);
        if (!r.ok()) return r;
    } else if (s.fused) {
        if (s.gate_up == nullptr) return error("ampere ffn: fused spec has no gate_up weight");
        Result r = fill_gemm_weight(*s.gate_up, "ffn gate_up", gg);
        if (!r.ok()) return r;
        const QuantFormat fmt = gg.fmt;
        const int64_t rb = gg.row_bytes;
        const bool row_scales = amp_format_uses_row_scales(fmt) && gg.scales != nullptr;
        const uint8_t* base = static_cast<const uint8_t*>(gg.weight);
        gg.out_dim = s.n_ff;
        gg.in_dim = s.n_embd;
        gg.x = in;
        gg.x_stride = s.n_embd;
        gg.out = gate_buf;
        gg.out_stride = s.n_ff;
        gg.rows = rows;
        gg.bias = s.gate_bias;
        GemmLaunchArgs gate_g = gg;
        gate_g.weight = base;
        gate_g.scales = gg.scales;
        r = launch_gemm(stream, gate_g);
        if (!r.ok()) return r;
        GemmLaunchArgs up_g = gg;
        up_g.weight = base + static_cast<int64_t>(s.n_ff) * rb;
        up_g.scales = row_scales ? gg.scales + s.n_ff : gg.scales;
        up_g.out = up_buf;
        up_g.bias = s.up_bias;
        r = launch_gemm(stream, up_g);
        if (!r.ok()) return r;
    } else {
        if (s.gate == nullptr || s.up == nullptr) return error("ampere ffn: split spec needs gate and up weights");
        GemmLaunchArgs ggate;
        Result r = fill_gemm_weight(*s.gate, "ffn gate", ggate);
        if (!r.ok()) return r;
        ggate.x = in;
        ggate.x_stride = s.n_embd;
        ggate.out = gate_buf;
        ggate.out_stride = s.n_ff;
        ggate.rows = rows;
        ggate.bias = s.gate_bias;
        r = launch_gemm(stream, ggate);
        if (!r.ok()) return r;
        GemmLaunchArgs gup;
        r = fill_gemm_weight(*s.up, "ffn up", gup);
        if (!r.ok()) return r;
        gup.x = in;
        gup.x_stride = s.n_embd;
        gup.out = up_buf;
        gup.out_stride = s.n_ff;
        gup.rows = rows;
        gup.bias = s.up_bias;
        r = launch_gemm(stream, gup);
        if (!r.ok()) return r;
    }

    ActivationLaunchArgs act;
    act.gate = gate_buf;
    act.up = s.gated ? up_buf : gate_buf;
    act.out = gate_buf;
    act.count = static_cast<int64_t>(rows) * s.n_ff;
    act.act = s.act;
    act.clamp = s.clamp;
    act.gate_softcap = s.gated ? s.gate_softcap : 0.0f;
    act.up_softcap = s.up_softcap;
    act.ungated = !s.gated;
    Result r = launch_activation(stream, act);
    if (!r.ok()) return r;

    if (s.down == nullptr) return error("ampere ffn: missing down weight");
    GemmLaunchArgs gdown;
    r = fill_gemm_weight(*s.down, "ffn down", gdown);
    if (!r.ok()) return r;
    gdown.x = gate_buf;
    gdown.x_stride = s.n_ff;
    gdown.out = out;
    gdown.out_stride = s.n_embd;
    gdown.rows = rows;
    gdown.bias = s.down_bias;
    gdown.out_bf16 = s.output_bf16;
    gdown.residual = s.add_residual ? (residual != nullptr ? residual : x) : nullptr;
    return launch_gemm(stream, gdown);
}

FfnSpec ffn_spec_from_plan(const FfnPlan& p) {
    FfnSpec s;
    s.n_embd = p.n_embd;
    s.n_ff = p.n_ff;
    s.norm_w = p.norm_w;
    s.eps = p.eps > 0.0f ? p.eps : 1e-6f;
    s.gated = !(p.gate_up.data == nullptr && p.gate.data == nullptr && p.up.data != nullptr &&
                amp_activation_ungated_supported(p.act));
    s.fused = s.gated && p.gate_up.data != nullptr && (p.gate.data == nullptr || p.up.data == nullptr);
    s.gate_up = &p.gate_up;
    s.gate = &p.gate;
    s.up = &p.up;
    s.down = &p.down;
    s.gate_bias = p.gate_bias;
    s.up_bias = p.up_bias;
    s.down_bias = p.down_bias;
    s.act = p.act;
    s.clamp = p.swiglu_clamp;
    s.add_residual = p.add_residual;
    s.output_bf16 = p.output_bf16;
    return s;
}

// ---- attention scratch --------------------------------------------------------------------------------------

struct AttentionScratch {
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* out = nullptr;
};

uint64_t attention_layout(const AttentionShape& s, int rows, AttentionScratch* out) {
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t nembd = static_cast<uint64_t>(s.n_embd);
    (void)nembd;
    const uint64_t qw = static_cast<uint64_t>(s.n_head) * s.head_dim * (s.gated_output ? 2 : 1);
    const uint64_t kvw = static_cast<uint64_t>(s.n_kv) * s.head_dim;
    const uint64_t outw = static_cast<uint64_t>(s.n_head) * s.head_dim;
    const uint64_t q_bytes = amp_align(r * qw * 4);
    const uint64_t k_bytes = amp_align(r * kvw * 4);
    const uint64_t v_bytes = amp_align(r * kvw * 4);
    const uint64_t o_bytes = amp_align(r * outw * 4);
    if (out != nullptr) {
        out->q = nullptr;
        out->k = nullptr;
        out->v = nullptr;
        out->out = nullptr;
    }
    return q_bytes + k_bytes + v_bytes + o_bytes;
}

Result partition_attention(const AttentionShape& s, int rows, void* base, uint64_t bytes, AttentionScratch& sc) {
    const uint64_t need = attention_layout(s, rows, nullptr);
    if (base == nullptr || bytes < need) {
        return error("ampere attention: scratch too small (need " + std::to_string(need) + " bytes)");
    }
    uint8_t* p = static_cast<uint8_t*>(base);
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t qw = static_cast<uint64_t>(s.n_head) * s.head_dim * (s.gated_output ? 2 : 1);
    const uint64_t kvw = static_cast<uint64_t>(s.n_kv) * s.head_dim;
    const uint64_t outw = static_cast<uint64_t>(s.n_head) * s.head_dim;
    sc.q = reinterpret_cast<float*>(p);
    p += amp_align(r * qw * 4);
    sc.k = reinterpret_cast<float*>(p);
    p += amp_align(r * kvw * 4);
    sc.v = reinterpret_cast<float*>(p);
    p += amp_align(r * kvw * 4);
    sc.out = reinterpret_cast<float*>(p);
    p += amp_align(r * outw * 4);
    return {};
}

Result build_attention_args(const AttentionPlan& plan, AttentionKernelArgs& a, const AttentionScratch& sc) {
    const AttentionShape& s = plan.shape;
    a.n_embd = s.n_embd;
    a.n_head = s.n_head;
    a.n_kv = s.n_kv;
    a.head_dim = s.head_dim;
    a.scale = s.scale;
    a.sliding_window = s.sliding_window;
    a.gated_output = s.gated_output;
    a.output_bf16 = s.output_bf16;
    a.rope = s.rope;
    a.q_norm = plan.q_norm;
    a.k_norm = plan.k_norm;
    a.out_gate_bias = plan.out_gate_bias;
    Result r = fill_attn_weight(plan.q, "attention q", a.q_w, a.q_fmt, a.q_row_bytes, a.q_rows, a.q_cols, a.q_scales);
    if (!r.ok()) return r;
    r = fill_attn_weight(plan.k, "attention k", a.k_w, a.k_fmt, a.k_row_bytes, a.k_rows, a.k_cols, a.k_scales);
    if (!r.ok()) return r;
    r = fill_attn_weight(plan.v, "attention v", a.v_w, a.v_fmt, a.v_row_bytes, a.v_rows, a.v_cols, a.v_scales);
    if (!r.ok()) return r;
    r = fill_attn_weight(plan.o, "attention o", a.o_w, a.o_fmt, a.o_row_bytes, a.o_rows, a.o_cols, a.o_scales);
    if (!r.ok()) return r;
    a.q_work = sc.q;
    a.k_work = sc.k;
    a.v_work = sc.v;
    a.attn_out = sc.out;
    return {};
}

// ---- MoE scratch layout --------------------------------------------------------------------------------------

struct MoeOffsets {
    uint64_t logits = 0;
    uint64_t scores = 0;
    uint64_t ids = 0;
    uint64_t weights = 0;
    uint64_t status = 0;
    uint64_t inter = 0;
    uint64_t shared = 0;
    uint64_t total = 0;
    bool use_shared_scores = false;
    int shared_ff = 0;
};

int moe_shared_n_ff(const MoePlan& p) {
    if (!p.has_shared) return 0;
    const int64_t ff = p.shared.gated ? p.shared.gate.rows : p.shared.up.rows;
    return ff > 0 ? static_cast<int>(ff) : p.n_ff;
}

MoeOffsets moe_layout(const MoePlan& p, int rows) {
    MoeOffsets o;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t n_exp = static_cast<uint64_t>(p.n_expert);
    const uint64_t topk = static_cast<uint64_t>(p.top_k);
    uint64_t off = 0;
    o.logits = off;
    off += amp_align(r * n_exp * 4);
    o.use_shared_scores = n_exp * 4 <= 48000;
    o.scores = off;
    if (!o.use_shared_scores) off += amp_align(n_exp * 4);
    o.ids = off;
    off += amp_align(r * topk * 4);
    o.weights = off;
    off += amp_align(r * topk * 4);
    o.status = off;
    off += amp_align(r * sizeof(uint32_t));  // per-row router status (always allocated/checked)
    o.inter = off;
    off += amp_align(r * static_cast<uint64_t>(p.n_ff) * 4);
    o.shared_ff = moe_shared_n_ff(p);
    o.shared = off;
    if (o.shared_ff > 0) off += amp_align(r * static_cast<uint64_t>(o.shared_ff) * 4) * 2;
    o.total = off;
    return o;
}

ExpertMatLaunch make_expert_mat(const WeightView& v, int64_t role_rows, int64_t role_cols, int64_t explicit_stride,
                                uint32_t layer_flags = 0) {
    ExpertMatLaunch m;
    m.data = v.data;
    m.fmt = v.fmt;
    int elems = 0, bytes = 0;
    amp_format_geometry(v.fmt, elems, bytes);
    m.row_bytes = v.row_bytes > 0 ? v.row_bytes : amp_format_row_bytes(v.fmt, v.cols > 0 ? v.cols : role_cols);
    const int64_t rows = v.rows > 0 ? v.rows : role_rows;
    m.expert_stride = explicit_stride > 0 ? explicit_stride : m.row_bytes * rows;
    m.scales = static_cast<const float*>(v.scales);
    m.unit_scale = ((v.flags | layer_flags) & kWeightFlagUnitScale) != 0;
    return m;
}

// Default host CPU expert fallback for host-backed / tier-managed MoE plans with no run_missed hook. Copies the
// device activation/routing rows to host, runs the shared OpTable::cpu expert path over the host pack blobs, and adds
// the routed contribution to the existing output (shared expert or zeros). Correctness fallback; no clamp/softcap.
Result moe_cpu_fallback(Device& device, const MoePlan& p, const float* x, float* out, int rows, const int32_t* ids,
                        const float* weights, bool prompt, void* stream) {
    if (device.caps().device_index < 0) {
        return error("ampere moe: host-backed experts need a CUDA device for the default CPU fallback (or supply "
                     "ExpertTierHooks::run_missed)");
    }
    if (p.swiglu_clamp != 0.0f || p.gate_softcap != 0.0f || p.up_softcap != 0.0f) {
        return refused("ampere moe: CPU fallback does not implement clamp/softcap on expert activations");
    }
    const ExpertLayerView& e = p.experts;
    const bool gated = e.gated;
    const bool fused = gated && e.gate_up.data != nullptr && (e.gate.data == nullptr || e.up.data == nullptr);
    if (gated && e.gate_up.data == nullptr) {
        if (e.gate.data == nullptr || e.up.data == nullptr) {
            return error("ampere moe: CPU fallback needs gate+up or gate_up expert blobs");
        }
        if (e.gate.fmt != e.up.fmt) {
            return refused("ampere moe: CPU fallback does not support mixed gate/up formats");
        }
    }
    if (!gated && e.up.data == nullptr) return error("ampere moe: CPU fallback needs ungated up blob");
    if (e.down.data == nullptr) return error("ampere moe: CPU fallback needs down blob");
    const QuantFormat up_fmt = gated ? (fused ? e.gate_up.fmt : e.up.fmt) : e.up.fmt;
    CpuExpertPlan cp;
    cp.n_embd = e.n_embd > 0 ? e.n_embd : p.n_embd;
    cp.n_ff = e.n_ff > 0 ? e.n_ff : p.n_ff;
    cp.n_expert = e.n_expert > 0 ? e.n_expert : p.n_expert;
    cp.gate_up_fmt = up_fmt;
    cp.down_fmt = e.down.fmt;
    cp.gated = gated;
    if (gated && fused) {
        cp.gate_up_weights = e.gate_up.data;
        cp.gate_up_expert_stride = e.gate_up_expert_stride;
    } else if (gated) {
        cp.gate_weights = e.gate.data;
        cp.up_weights = e.up.data;
        cp.gate_expert_stride = e.gate_expert_stride;
        cp.up_expert_stride = e.up_expert_stride;
    } else {
        cp.up_weights = e.up.data;
        cp.up_expert_stride = e.up_expert_stride;
    }
    cp.down_weights = e.down.data;
    cp.down_expert_stride = e.down_expert_stride;
    cp.flags = static_cast<uint32_t>(p.act);
    CpuBridge bridge;
    Result br = CpuBridge::open(device, bridge);
    if (!br.ok()) return br;

    const int n_embd = cp.n_embd;
    const int top_k = p.top_k;
    const size_t io_elems = static_cast<size_t>(rows) * static_cast<size_t>(n_embd);
    const size_t route_elems = static_cast<size_t>(rows) * static_cast<size_t>(top_k);
    std::vector<float> hx(io_elems), hout(io_elems), hw(route_elems);
    std::vector<int32_t> hid(route_elems);
    std::vector<float> delta(io_elems, 0.0f);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto copy = [&](void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) -> Result {
        const cudaError_t err = cudaMemcpyAsync(dst, src, bytes, kind, st);
        if (err != cudaSuccess) {
            return error(std::string("ampere moe: CPU fallback cudaMemcpyAsync failed: ") +
                         cudaGetErrorString(err));
        }
        return {};
    };
    Result cr = copy(hx.data(), x, io_elems * sizeof(float), cudaMemcpyDeviceToHost);
    if (!cr.ok()) return cr;
    cr = copy(hout.data(), out, io_elems * sizeof(float), cudaMemcpyDeviceToHost);
    if (!cr.ok()) return cr;
    cr = copy(hid.data(), ids, route_elems * sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (!cr.ok()) return cr;
    if (weights != nullptr) {
        cr = copy(hw.data(), weights, route_elems * sizeof(float), cudaMemcpyDeviceToHost);
        if (!cr.ok()) return cr;
    } else {
        std::fill(hw.begin(), hw.end(), 1.0f);
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        return error("ampere moe: CPU fallback stream sync failed");
    }
    CpuExpertArgs ca;
    ca.plan = &cp;
    ca.x = hx.data();
    ca.out = delta.data();
    ca.rows = rows;
    ca.ids = hid.data();
    ca.weights = hw.data();
    ca.top_k = top_k;
    ca.n_threads = 0;
    Result rr = prompt ? bridge.prompt(ca) : bridge.decode(ca);
    if (!rr.ok()) return rr;
    for (size_t i = 0; i < io_elems; ++i) hout[i] += delta[i];
    cr = copy(out, hout.data(), io_elems * sizeof(float), cudaMemcpyHostToDevice);
    if (!cr.ok()) return cr;
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        return error("ampere moe: CPU fallback H2D sync failed");
    }
    return {};
}

Result moe_run(Device& device, const MoePlan& p, const float* x, float* out, int rows, RouterOut* router_io,
               bool routing_precomputed, const RouterOut* precomputed, bool prompt, ExpertTierHooks* tier,
               Scratch scratch, void* stream) {
    if (x == nullptr || out == nullptr || rows <= 0) return error("ampere moe: invalid x/out/rows");
    if (p.n_embd <= 0 || p.n_ff <= 0 || p.n_expert <= 0 || p.top_k <= 0) {
        return error("ampere moe: invalid plan geometry");
    }
    if ((p.backend_tag & kMoePlanPrepared) == 0 && (p.experts.flags & kExpertLayerFlagDeviceResident) == 0) {
        return error("ampere moe: experts are not prepared (run prepare_stage_plan first)");
    }
    // Runtime expert I8/F8_E4M3 scale guard (also covers externally device-resident / unprepared plans).
    Result er = amp_expert_scale_guard(p.experts.gate_up, p.experts.flags, "gate_up", "ampere");
    if (!er.ok()) return er;
    er = amp_expert_scale_guard(p.experts.gate, p.experts.flags, "gate", "ampere");
    if (!er.ok()) return er;
    er = amp_expert_scale_guard(p.experts.up, p.experts.flags, "up", "ampere");
    if (!er.ok()) return er;
    er = amp_expert_scale_guard(p.experts.down, p.experts.flags, "down", "ampere");
    if (!er.ok()) return er;
    const MoeOffsets off = moe_layout(p, rows);
    if (scratch.data == nullptr || scratch.bytes < off.total) {
        return error("ampere moe: scratch too small (need " + std::to_string(off.total) + " bytes)");
    }
    uint8_t* base = static_cast<uint8_t*>(scratch.data);
    float* logits_buf = reinterpret_cast<float*>(base + off.logits);
    float* scores_buf = off.use_shared_scores ? nullptr : reinterpret_cast<float*>(base + off.scores);
    int32_t* ids_buf = reinterpret_cast<int32_t*>(base + off.ids);
    float* weights_buf = reinterpret_cast<float*>(base + off.weights);
    uint32_t* status_buf = reinterpret_cast<uint32_t*>(base + off.status);
    float* inter_buf = reinterpret_cast<float*>(base + off.inter);
    uint8_t* shared_base = base + off.shared;

    ExpertTierHooks* hooks = tier != nullptr ? tier : p.tier;
    if (hooks != nullptr && hooks->prepare_layer != nullptr) {
        Result hr = hooks->prepare_layer(hooks->user, p.experts, Stream{stream});
        if (!hr.ok()) return hr;
    }

    int32_t* ids = ids_buf;
    float* weights = weights_buf;
    if (routing_precomputed) {
        if (precomputed == nullptr || precomputed->ids == nullptr || precomputed->weights == nullptr) {
            return error("ampere moe prompt: precomputed routing needs ids and weights");
        }
        ids = const_cast<int32_t*>(precomputed->ids);
        weights = const_cast<float*>(precomputed->weights);
        if (precomputed->status != nullptr) {
            Result sr = check_router_status_device(device, stream, precomputed->status, rows,
                                                   "ampere moe precomputed router");
            if (!sr.ok()) return sr;
        }
    } else {
        float* logits_ptr = logits_buf;
        int32_t* ids_out = router_io != nullptr && router_io->ids != nullptr ? router_io->ids : ids_buf;
        float* weights_out = router_io != nullptr && router_io->weights != nullptr ? router_io->weights : weights_buf;
        if (router_io != nullptr && router_io->logits != nullptr) logits_ptr = router_io->logits;
        ids = ids_out;
        weights = weights_out;
        Result wr = weight_resident(p.router.router, "moe router");
        if (!wr.ok()) return wr;
        RouterLaunchArgs ra;
        ra.weight = p.router.router.data;
        ra.fmt = weight_fmt(p.router.router);
        ra.row_bytes = weight_row_bytes(p.router.router);
        ra.scales = static_cast<const float*>(p.router.router.scales);
        ra.n_embd = p.router.n_embd > 0 ? p.router.n_embd : p.n_embd;
        ra.n_expert = p.router.n_expert > 0 ? p.router.n_expert : p.n_expert;
        ra.top_k = p.router.top_k > 0 ? p.router.top_k : p.top_k;
        ra.score = p.router.score;
        ra.normalize = p.router.normalize;
        ra.routed_scale = p.router.routed_scale;
        ra.softcap = p.router.softcap;
        ra.bias = p.router.bias;
        ra.route_flags = p.router.route_flags;
        uint32_t* status_out = router_io != nullptr ? router_io->status : status_buf;
        if (status_out == nullptr) {
            status_out = status_buf;
            if (router_io != nullptr) router_io->status = status_out;
        }
        ra.status = status_out;
        ra.x = x;
        ra.x_stride = p.n_embd;
        ra.logits = logits_ptr;
        ra.scores_work = scores_buf;
        ra.ids = ids_out;
        ra.weights = weights_out;
        ra.rows = rows;
        ra.shared_scores_bytes = off.use_shared_scores ? static_cast<uint64_t>(p.n_expert) * 4 : 0;
        Result lr = launch_router(stream, ra);
        if (!lr.ok()) return lr;
        Result sr = check_router_status_device(device, stream, status_out, rows, "ampere moe router");
        if (!sr.ok()) return sr;
    }

    // Shared expert or zero output before routed contribution.
    if (p.has_shared) {
        FfnSpec spec;
        spec.n_embd = p.n_embd;
        spec.n_ff = off.shared_ff > 0 ? off.shared_ff : p.n_ff;
        spec.gated = p.shared.gated;
        spec.fused = false;
        spec.gate = p.shared.gated ? &p.shared.gate : nullptr;
        spec.up = &p.shared.up;
        spec.down = &p.shared.down;
        spec.gate_bias = p.shared.gated ? p.shared.gate_bias : nullptr;
        spec.up_bias = p.shared.up_bias;
        spec.down_bias = p.shared.down_bias;
        spec.act = p.shared.act;
        spec.clamp = p.shared.swiglu_clamp;
        spec.add_residual = false;
        spec.output_bf16 = false;
        const uint64_t shared_bytes = off.shared_ff > 0
                                          ? (amp_align(static_cast<uint64_t>(rows) * off.shared_ff * 4) * 2)
                                          : 0;
        Result r = run_ffn_spec(spec, x, out, nullptr, rows, shared_base, shared_bytes, stream);
        if (!r.ok()) return r;
    } else {
        Result r = launch_zero(stream, out, static_cast<int64_t>(rows) * p.n_embd * 4);
        if (!r.ok()) return r;
    }

    if (hooks != nullptr && hooks->run_missed != nullptr) {
        // Shared driver owns routed expert execution (CPU pool / peer / tiering): it adds the weighted routed
        // contribution into out (which already holds the shared expert or zeros).
        Result hr = hooks->run_missed(hooks->user, p.experts, x, out, rows, ids, weights, p.top_k, Stream{stream});
        if (!hr.ok()) return hr;
        return {};
    }

    if ((p.experts.flags & kExpertLayerFlagDeviceResident) == 0) {
        // Host-backed / tier-managed plan without a run_missed hook: default CPU expert fallback over the host blobs.
        return moe_cpu_fallback(device, p, x, out, rows, ids, weights, prompt, stream);
    }

    if (p.experts.gated) {
        for (int i = 0; i < 2; ++i) {
            const WeightView* v = i == 0 ? &p.experts.gate_up : &p.experts.gate;
            if (v->data != nullptr && !amp_format_is_supported(v->fmt)) {
                return refused("ampere moe: unsupported expert format");
            }
        }
    } else if (!amp_format_is_supported(p.experts.up.fmt)) {
        return refused("ampere moe: unsupported ungated expert up format");
    }
    if (!amp_format_is_supported(p.experts.down.fmt)) {
        return refused("ampere moe: unsupported expert down format");
    }
    const bool fused = p.experts.gated && p.experts.gate_up.data != nullptr &&
                       (p.experts.gate.data == nullptr || p.experts.up.data == nullptr);
    MoeExpertLaunchArgs ea;
    ea.n_embd = p.experts.n_embd > 0 ? p.experts.n_embd : p.n_embd;
    ea.n_ff = p.experts.n_ff > 0 ? p.experts.n_ff : p.n_ff;
    ea.n_expert = p.experts.n_expert > 0 ? p.experts.n_expert : p.n_expert;
    ea.top_k = p.top_k;
    ea.rows = rows;
    ea.gated = p.experts.gated;
    ea.fused_gate_up = fused;
    if (p.experts.gated) {
        ea.gate_up = make_expert_mat(p.experts.gate_up, 2 * ea.n_ff, ea.n_embd,
                                     p.experts.gate_up_expert_stride, p.experts.flags);
        ea.gate = make_expert_mat(p.experts.gate, ea.n_ff, ea.n_embd, p.experts.gate_expert_stride, p.experts.flags);
    }
    ea.up = make_expert_mat(p.experts.up, ea.n_ff, ea.n_embd, p.experts.up_expert_stride, p.experts.flags);
    ea.down = make_expert_mat(p.experts.down, ea.n_embd, ea.n_ff, p.experts.down_expert_stride, p.experts.flags);
    ea.act = p.act;
    ea.clamp = p.swiglu_clamp;
    ea.gate_softcap = p.gate_softcap;
    ea.up_softcap = p.up_softcap;
    ea.x = x;
    ea.x_stride = p.n_embd;
    ea.ids = ids;
    ea.weights = weights;
    ea.out = out;
    ea.out_stride = p.n_embd;
    ea.intermediate = inter_buf;
    return launch_moe_experts(stream, ea);
}

// ---- mixer helpers ------------------------------------------------------------------------------------------

int mixer_channels(const MixerPlan& p) {
    if (p.backend_tag > 0) return static_cast<int>(p.backend_tag);
    const MixerShape& s = p.shape;
    return s.inner_size > 0 ? s.inner_size : 3 * s.n_head * s.head_dim;
}

void mixer_partition(const MixerPlan& p, int rows, void* base, MixerLaunchArgs& a) {
    const MixerShape& s = p.shape;
    const int channels = mixer_channels(p);
    const int value_dim = s.n_head * s.head_dim;
    uint8_t* ptr = static_cast<uint8_t*>(base);
    const uint64_t r = static_cast<uint64_t>(rows);
    a.qkv_work = reinterpret_cast<float*>(ptr);
    ptr += amp_align(r * channels * 4);
    a.z_work = reinterpret_cast<float*>(ptr);
    ptr += amp_align(r * value_dim * 4);
    a.gate_work = reinterpret_cast<float*>(ptr);
    ptr += amp_align(r * s.n_head * 4);
    a.beta_work = reinterpret_cast<float*>(ptr);
    ptr += amp_align(r * s.n_head * 4);
    a.o_work = reinterpret_cast<float*>(ptr);
}

struct MambaDims {
    int64_t inner = 0;
    int64_t groups = 0;
    int64_t state = 0;
    int64_t dt_width = 0;
    int64_t conv_dim = 0;
    int64_t in_proj_width = 0;
};

bool mamba_dims_from_shape(const MixerShape& s, MambaDims& d, std::string& why) {
    if (s.n_embd <= 0 || s.n_head <= 0 || s.head_dim <= 0 || s.inner_size <= 0 || s.state_size <= 0 ||
        s.group_count <= 0) {
        why = "Mamba shape n_embd/n_head/head_dim/inner_size/state_size/group_count not populated";
        return false;
    }
    if (s.inner_size != s.n_head * s.head_dim) {
        why = "Mamba inner_size must equal n_head * head_dim";
        return false;
    }
    if (s.n_head % s.group_count != 0) {
        why = "Mamba n_head must be divisible by group_count";
        return false;
    }
    if (s.time_step_rank > 0 && s.time_step_rank != s.n_head) {
        why = "Mamba-2 requires per-head dt (time_step_rank must equal n_head)";
        return false;
    }
    if (s.conv_width < 1 || s.conv_width > 8) {
        why = "Mamba conv_width must be in 1..8";
        return false;
    }
    if (s.state_size > 256) {
        why = "Mamba state_size > 256 unsupported by portable kernel";
        return false;
    }
    d.inner = s.inner_size;
    d.groups = s.group_count;
    d.state = s.state_size;
    d.dt_width = s.n_head;
    d.conv_dim = d.inner + 2 * d.groups * d.state;
    d.in_proj_width = d.inner + d.conv_dim + d.dt_width;
    return true;
}

Result fill_mixer_weight(const WeightPlan& w, const char* what, const void*& data, QuantFormat& fmt, int64_t& rb,
                         int64_t& rows, int64_t& cols, const float*& scales) {
    Result r = weight_resident(w, what);
    if (!r.ok()) return r;
    fmt = weight_fmt(w);
    data = w.data;
    rb = weight_row_bytes(w);
    rows = w.rows;
    cols = w.cols;
    scales = static_cast<const float*>(w.scales);
    return {};
}

Result build_mamba_mixer_args(const MixerPlan& p, const MixerArgs& args, MixerLaunchArgs& a) {
    const MixerShape& s = p.shape;
    MambaDims d;
    std::string why;
    if (!mamba_dims_from_shape(s, d, why)) return error(std::string("ampere mixer: ") + why);
    if (args.rows <= 0 || args.x == nullptr || args.out == nullptr) {
        return error("ampere mixer: invalid rows/x/out");
    }
    if (p.dt_bias == nullptr || p.ssm_a == nullptr || p.ssm_d == nullptr) {
        return error("ampere mixer: Mamba dt_bias/ssm_a/ssm_d are null");
    }
    if (p.norm_eps <= 0.0f) return error("ampere mixer: Mamba norm_eps must be > 0");
    if ((p.flags & ~kMixerFlagNoDtClamp) != 0) return refused("ampere mixer: unknown Mamba plan flags");
    if (p.backend_tag != 0 && p.backend_tag != static_cast<uint32_t>(d.conv_dim)) {
        return error("ampere mixer: Mamba plan backend_tag does not match conv_dim (was prepare_mixer run?)");
    }
    a.shape = s;
    a.group_count = static_cast<int>(d.groups);
    a.dt_width = static_cast<int>(d.dt_width);
    a.conv_dim = static_cast<int>(d.conv_dim);
    a.in_proj_width = static_cast<int>(d.in_proj_width);
    a.norm_eps = p.norm_eps;
    a.flags = p.flags;
    a.dt_bias = p.dt_bias;
    a.ssm_a = p.ssm_a;
    a.ssm_d = p.ssm_d;
    a.conv_bias = p.conv_bias;
    Result r = fill_mixer_weight(p.qkv, "mixer ssm_in", a.qkv_w, a.qkv_fmt, a.qkv_row_bytes, a.qkv_rows,
                                 a.qkv_cols, a.qkv_scales);
    if (!r.ok()) return r;
    r = fill_mixer_weight(p.conv, "mixer conv1d", a.conv_w, a.conv_fmt, a.conv_row_bytes, a.conv_rows,
                          a.conv_cols, a.conv_scales);
    if (!r.ok()) return r;
    r = fill_mixer_weight(p.out, "mixer ssm_out", a.out_w, a.out_fmt, a.out_row_bytes, a.out_rows, a.out_cols,
                          a.out_scales);
    if (!r.ok()) return r;
    if (a.qkv_rows != d.in_proj_width || a.qkv_cols != s.n_embd || a.conv_rows != d.conv_dim ||
        a.conv_cols != s.conv_width || a.out_rows != s.n_embd || a.out_cols != d.inner) {
        return error("ampere mixer: Mamba weight shape does not match MixerShape");
    }
    a.ssm_norm = p.ssm_norm;
    a.norm_data = nullptr;
    a.norm_fmt = QuantFormat::Unknown;
    if (p.ssm_norm == nullptr) {
        if (p.norm.data == nullptr) return error("ampere mixer: Mamba ssm_norm is missing");
        const void* ndata = nullptr;
        QuantFormat nfmt = QuantFormat::Unknown;
        int64_t nrb = 0, nrows = 0, ncols = 0;
        const float* nscales = nullptr;
        r = fill_mixer_weight(p.norm, "mixer ssm norm", ndata, nfmt, nrb, nrows, ncols, nscales);
        if (!r.ok()) return r;
        if (nfmt != QuantFormat::F32 && nfmt != QuantFormat::F16 && nfmt != QuantFormat::BF16) {
            return refused("ampere mixer: Mamba norm WeightPlan format must be F32/F16/BF16");
        }
        if (nrows * ncols != d.inner) {
            return error("ampere mixer: Mamba norm WeightPlan must contain inner_size values");
        }
        a.norm_data = ndata;
        a.norm_fmt = nfmt;
    }
    void* state = args.state != nullptr ? args.state : p.state;
    const int64_t state_bytes = p.state_bytes;
    const int64_t need_state =
        ((static_cast<int64_t>(s.conv_width) - 1) * d.conv_dim + s.n_head * s.head_dim * d.state) * 4;
    if (state == nullptr || state_bytes < need_state) {
        return refused("ampere mixer: state buffer missing or smaller than " + std::to_string(need_state) +
                       " bytes");
    }
    a.state = state;
    a.state_bytes = state_bytes;
    const uint64_t need = mixer_scratch_bytes(p, args.rows);
    if (args.scratch.data == nullptr || args.scratch.bytes < need) {
        return error("ampere mixer: scratch too small (need " + std::to_string(need) + " bytes)");
    }
    uint8_t* ptr = static_cast<uint8_t*>(args.scratch.data);
    const uint64_t rows_u = static_cast<uint64_t>(args.rows);
    a.qkv_work = reinterpret_cast<float*>(ptr);
    ptr += amp_align(rows_u * static_cast<uint64_t>(d.in_proj_width) * 4);
    a.xbc_work = reinterpret_cast<float*>(ptr);
    ptr += amp_align(rows_u * static_cast<uint64_t>(d.conv_dim) * 4);
    a.y_work = reinterpret_cast<float*>(ptr);
    a.x = args.x;
    a.out = args.out;
    a.rows = args.rows;
    a.pos0 = args.pos0;
    return {};
}

Result build_mixer_args(const MixerPlan& p, const MixerArgs& args, MixerLaunchArgs& a) {
    const MixerShape& s = p.shape;
    if (s.kind == MixerKind::Mamba) return build_mamba_mixer_args(p, args, a);
    if (s.kind != MixerKind::Gdn) {
        return refused("ampere mixer: only MixerKind::Gdn and MixerKind::Mamba are implemented");
    }
    const int channels = mixer_channels(p);
    const int value_dim = s.n_head * s.head_dim;
    if (s.n_embd <= 0 || s.head_dim <= 0 || s.n_head <= 0 || s.conv_width != 4) {
        return error("ampere mixer: invalid GDN shape");
    }
    if (args.rows <= 0 || args.x == nullptr || args.out == nullptr) {
        return error("ampere mixer: invalid rows/x/out");
    }
    a.shape = s;
    if (s.inner_size == 0) a.shape.inner_size = channels;
    Result r = fill_mixer_weight(p.qkv, "mixer qkv", a.qkv_w, a.qkv_fmt, a.qkv_row_bytes, a.qkv_rows, a.qkv_cols,
                                 a.qkv_scales);
    if (!r.ok()) return r;
    const WeightPlan& zw = p.z.data != nullptr ? p.z : p.gate;
    r = fill_mixer_weight(zw, "mixer z/gate", a.z_w, a.z_fmt, a.z_row_bytes, a.z_rows, a.z_cols, a.z_scales);
    if (!r.ok()) return r;
    r = fill_mixer_weight(p.a, "mixer a", a.a_w, a.a_fmt, a.a_row_bytes, a.a_rows, a.a_cols, a.a_scales);
    if (!r.ok()) return r;
    r = fill_mixer_weight(p.b, "mixer b", a.b_w, a.b_fmt, a.b_row_bytes, a.b_rows, a.b_cols, a.b_scales);
    if (!r.ok()) return r;
    r = fill_mixer_weight(p.conv, "mixer conv", a.conv_w, a.conv_fmt, a.conv_row_bytes, a.conv_rows, a.conv_cols,
                          a.conv_scales);
    if (!r.ok()) return r;
    r = fill_mixer_weight(p.out, "mixer out", a.out_w, a.out_fmt, a.out_row_bytes, a.out_rows, a.out_cols,
                          a.out_scales);
    if (!r.ok()) return r;
    if (a.qkv_rows != channels || a.qkv_cols != s.n_embd || a.z_rows != value_dim || a.z_cols != s.n_embd ||
        a.a_rows != s.n_head || a.a_cols != s.n_embd || a.b_rows != s.n_head || a.b_cols != s.n_embd ||
        a.conv_rows != channels || a.conv_cols != 4 || a.out_rows != s.n_embd || a.out_cols != value_dim) {
        return error("ampere mixer: weight shape does not match MixerShape");
    }
    a.dt_bias = p.dt_bias;
    a.a_log = p.a_log;
    a.flags = p.flags;
    a.norm_w = p.norm_w;
    a.norm_data = nullptr;
    a.norm_fmt = QuantFormat::Unknown;
    if (p.norm_w == nullptr && p.norm.data != nullptr) {
        Result nr = weight_resident(p.norm, "mixer norm");
        if (!nr.ok()) return nr;
        a.norm_data = p.norm.data;
        a.norm_fmt = weight_fmt(p.norm);
    }
    void* state = args.state != nullptr ? args.state : p.state;
    int64_t state_bytes = p.state_bytes;
    const int64_t need_state =
        (static_cast<int64_t>(3) * channels + static_cast<int64_t>(s.head_dim) * s.n_head * s.head_dim) * 4;
    if (state == nullptr || state_bytes < need_state) {
        return refused("ampere mixer: state buffer missing or smaller than " + std::to_string(need_state) +
                       " bytes");
    }
    a.state = state;
    a.state_bytes = state_bytes;
    const uint64_t need = mixer_scratch_bytes(p, args.rows);
    if (args.scratch.data == nullptr || args.scratch.bytes < need) {
        return error("ampere mixer: scratch too small (need " + std::to_string(need) + " bytes)");
    }
    a.x = args.x;
    a.out = args.out;
    a.rows = args.rows;
    a.pos0 = args.pos0;
    mixer_partition(p, args.rows, args.scratch.data, a);
    return {};
}

}  // namespace

// ---- exported scratch helpers -------------------------------------------------------------------------------

uint64_t ffn_scratch_bytes(const FfnPlan& plan, int rows) {
    return ffn_spec_scratch_bytes(ffn_spec_from_plan(plan), rows);
}

uint64_t attention_scratch_bytes(const AttentionPlan& plan, int rows) {
    return attention_layout(plan.shape, rows, nullptr);
}

uint64_t router_scratch_bytes(const RouterPlan& plan, int rows) {
    uint64_t off = amp_align(static_cast<uint64_t>(rows) * plan.n_expert * 4);
    if (static_cast<uint64_t>(plan.n_expert) * 4 > 48000) off += amp_align(static_cast<uint64_t>(plan.n_expert) * 4);
    off += amp_align(static_cast<uint64_t>(rows) * sizeof(uint32_t));  // device RouterOut.status words
    return off;
}

uint64_t moe_scratch_bytes(const MoePlan& plan, int rows) { return moe_layout(plan, rows).total; }

uint64_t mixer_scratch_bytes(const MixerPlan& plan, int rows) {
    const MixerShape& s = plan.shape;
    const uint64_t r = static_cast<uint64_t>(rows);
    if (s.kind == MixerKind::Mamba) {
        MambaDims d;
        std::string why;
        if (!mamba_dims_from_shape(s, d, why)) return 0;
        return amp_align(r * static_cast<uint64_t>(d.in_proj_width) * 4) +
               amp_align(r * static_cast<uint64_t>(d.conv_dim) * 4) +
               amp_align(r * static_cast<uint64_t>(d.inner) * 4);
    }
    const int channels = mixer_channels(plan);
    const int value_dim = s.n_head * s.head_dim;
    return amp_align(r * channels * 4) + amp_align(r * value_dim * 4) + amp_align(r * s.n_head * 4) * 2 +
           amp_align(r * value_dim * 4);
}

uint64_t head_scratch_bytes(const HeadPlan& plan, int rows) {
    if (plan.norm_w == nullptr) return 0;
    return amp_align(static_cast<uint64_t>(rows) * plan.n_embd * 4);
}

uint64_t sample_scratch_bytes(const SamplePlan& plan, int rows) {
    return amp_align(static_cast<uint64_t>(rows) * plan.n_vocab * 4);
}

// ---- stage op callbacks --------------------------------------------------------------------------------------

Result ffn_decode_op(Device& /*device*/, const FfnPlan& plan, const FfnDecodeArgs& args) {
    FfnSpec spec = ffn_spec_from_plan(plan);
    return run_ffn_spec(spec, args.x, args.out, args.residual, args.rows, args.scratch.data, args.scratch.bytes,
                        args.stream.handle);
}

Result ffn_prompt_op(Device& /*device*/, const FfnPlan& plan, const FfnPromptArgs& args) {
    FfnSpec spec = ffn_spec_from_plan(plan);
    return run_ffn_spec(spec, args.x, args.out, args.residual, args.rows, args.scratch.data, args.scratch.bytes,
                        args.stream.handle);
}

Result router_topk_op(Device& device, const RouterPlan& plan, const float* x, int rows, RouterOut& out,
                      Scratch scratch, Stream stream) {
    if (x == nullptr || rows <= 0) return error("ampere router: invalid x/rows");
    if (out.ids == nullptr || out.weights == nullptr) return error("ampere router: RouterOut ids/weights are null");
    Result wr = weight_resident(plan.router, "router weight");
    if (!wr.ok()) return wr;
    const uint64_t need_logits = out.logits == nullptr ? amp_align(static_cast<uint64_t>(rows) * plan.n_expert * 4) : 0;
    const bool shared_scores = static_cast<uint64_t>(plan.n_expert) * 4 <= 48000;
    const uint64_t need_scores = shared_scores ? 0 : amp_align(static_cast<uint64_t>(plan.n_expert) * 4);
    const uint64_t need_status = out.status == nullptr ? amp_align(static_cast<uint64_t>(rows) * sizeof(uint32_t)) : 0;
    const uint64_t need_total = need_logits + need_scores + need_status;
    if (need_total > 0 && (scratch.data == nullptr || scratch.bytes < need_total)) {
        return error("ampere router: scratch too small (need " + std::to_string(need_total) + " bytes)");
    }
    uint8_t* p = static_cast<uint8_t*>(scratch.data);
    float* logits = out.logits != nullptr ? out.logits : reinterpret_cast<float*>(p);
    if (out.logits == nullptr) p += need_logits;
    float* scores = shared_scores ? nullptr : reinterpret_cast<float*>(p);
    uint32_t* status = amp_router_status_bind(out, scratch.data, need_logits + need_scores, rows);
    RouterLaunchArgs ra;
    ra.weight = plan.router.data;
    ra.fmt = weight_fmt(plan.router);
    ra.row_bytes = weight_row_bytes(plan.router);
    ra.scales = static_cast<const float*>(plan.router.scales);
    ra.n_embd = plan.n_embd;
    ra.n_expert = plan.n_expert;
    ra.top_k = plan.top_k;
    ra.score = plan.score;
    ra.normalize = plan.normalize;
    ra.routed_scale = plan.routed_scale;
    ra.softcap = plan.softcap;
    ra.bias = plan.bias;
    ra.route_flags = plan.route_flags;
    ra.status = status;
    ra.x = x;
    ra.x_stride = plan.n_embd;
    ra.logits = logits;
    ra.scores_work = scores;
    ra.ids = out.ids;
    ra.weights = out.weights;
    ra.rows = rows;
    ra.shared_scores_bytes = shared_scores ? static_cast<uint64_t>(plan.n_expert) * 4 : 0;
    Result lr = launch_router(stream.handle, ra);
    if (!lr.ok()) return lr;
    return check_router_status_device(device, stream.handle, status, rows, "ampere router");
}

Result moe_decode_op(Device& device, const MoePlan& plan, const MoeDecodeArgs& args) {
    return moe_run(device, plan, args.x, args.out, args.rows, args.router_out, false, nullptr, false, args.tier,
                   args.scratch, args.stream.handle);
}

Result moe_prompt_op(Device& device, const MoePlan& plan, const MoePromptArgs& args) {
    const bool precomputed = args.router_out != nullptr && args.router_out->ids != nullptr &&
                             args.router_out->weights != nullptr;
    // Internally routed prompt: if the caller preallocated a status device buffer in router_out, use it without
    // mutating the const descriptor (moe_run only reads its fields when status is non-null); otherwise scratch is used.
    RouterOut* router_io = nullptr;
    if (!precomputed && args.router_out != nullptr && args.router_out->status != nullptr) {
        router_io = const_cast<RouterOut*>(args.router_out);
    }
    return moe_run(device, plan, args.x, args.out, args.rows, router_io, precomputed, args.router_out, true,
                   args.tier, args.scratch, args.stream.handle);
}

namespace {
Result validate_attention_kv(const KvCacheView& kv, int head_dim, const char* what) {
    if (kv.format != KvFormat::F32 && kv.format != KvFormat::F16 && kv.format != KvFormat::INT8) {
        return refused(std::string("ampere ") + what + ": unsupported KV format (use f32/fp16/int8)");
    }
    if (kv.format == KvFormat::INT8) {
        if (head_dim % 64 != 0) {
            return refused(std::string("ampere ") + what +
                           ": INT8 KV requires head_dim to be a multiple of 64 (per-64 scales)");
        }
        if (kv.k_scales == nullptr || kv.v_scales == nullptr) {
            return error(std::string("ampere ") + what + ": INT8 KV requires k_scales/v_scales buffers");
        }
        if (kv.far.from != INT64_MAX && (kv.far.k_scales == nullptr || kv.far.v_scales == nullptr)) {
            return error(std::string("ampere ") + what + ": INT8 far KV requires far scale buffers");
        }
    }
    return {};
}
}  // namespace

Result attention_decode_op(Device& /*device*/, const AttentionPlan& plan, const AttentionDecodeArgs& args) {
    if (args.tree_mask != nullptr) {
        return refused("ampere attention: tree_mask verify windows need a model verify extension (not implemented "
                       "in the generic attention op)");
    }
    if (args.rows <= 0 || args.x == nullptr || args.out == nullptr) return error("ampere attention: invalid args");
    Result kvr = validate_attention_kv(args.kv, plan.shape.head_dim, "attention");
    if (!kvr.ok()) return kvr;
    AttentionScratch sc;
    Result r = partition_attention(plan.shape, args.rows, args.scratch.data, args.scratch.bytes, sc);
    if (!r.ok()) return r;
    AttentionKernelArgs a;
    r = build_attention_args(plan, a, sc);
    if (!r.ok()) return r;
    a.x = args.x;
    a.out = args.out;
    a.rows = args.rows;
    a.pos0 = args.pos0;
    a.pos_dev = args.pos_dev;
    a.kv = args.kv;
    return launch_attention(args.stream.handle, a);
}

Result attention_prompt_op(Device& /*device*/, const AttentionPlan& plan, const AttentionPromptArgs& args) {
    if (args.rows <= 0 || args.x == nullptr || args.out == nullptr) return error("ampere attention: invalid args");
    Result kvr = validate_attention_kv(args.kv, plan.shape.head_dim, "attention");
    if (!kvr.ok()) return kvr;
    AttentionScratch sc;
    Result r = partition_attention(plan.shape, args.rows, args.scratch.data, args.scratch.bytes, sc);
    if (!r.ok()) return r;
    AttentionKernelArgs a;
    r = build_attention_args(plan, a, sc);
    if (!r.ok()) return r;
    a.x = args.x;
    a.out = args.out;
    a.rows = args.rows;
    a.pos0 = args.pos0;
    a.kv = args.kv;
    return launch_attention(args.stream.handle, a);
}

Result attention_batch_op(Device& /*device*/, const AttentionPlan& plan, const AttentionBatchArgs& args) {
    if (args.n_segs <= 0 || args.segs == nullptr || args.q_or_x == nullptr || args.out == nullptr) {
        return error("ampere attention batch: invalid args");
    }
    int max_rows = 0;
    int total_rows = 0;
    for (int i = 0; i < args.n_segs; ++i) {
        if (args.segs[i].rows < 0) return error("ampere attention batch: negative rows");
        if (args.segs[i].tree_mask != nullptr) {
            return refused("ampere attention batch: tree_mask segments need a verify extension");
        }
        if (args.segs[i].rows > max_rows) max_rows = args.segs[i].rows;
        total_rows += args.segs[i].rows;
        Result kvr = validate_attention_kv(args.segs[i].kv, plan.shape.head_dim, "attention batch");
        if (!kvr.ok()) return kvr;
    }
    if (max_rows <= 0) return error("ampere attention batch: no rows");
    AttentionScratch sc;
    Result r = partition_attention(plan.shape, max_rows, args.scratch.data, args.scratch.bytes, sc);
    if (!r.ok()) return r;
    AttentionKernelArgs base;
    r = build_attention_args(plan, base, sc);
    if (!r.ok()) return r;
    int64_t row_off = 0;
    for (int i = 0; i < args.n_segs; ++i) {
        const AttentionSeg& seg = args.segs[i];
        if (seg.rows == 0) continue;
        AttentionKernelArgs a = base;
        a.x = args.q_or_x + row_off * plan.shape.n_embd;
        a.out = args.out + row_off * plan.shape.n_embd;
        a.rows = seg.rows;
        a.pos0 = seg.pos0;
        a.pos_dev = seg.pos_dev;
        a.kv = seg.kv;
        r = launch_attention(args.stream.handle, a);
        if (!r.ok()) return r;
        row_off += seg.rows;
    }
    (void)total_rows;
    return {};
}

Result mixer_step_op(Device& /*device*/, const MixerPlan& plan, const MixerArgs& args) {
    MixerLaunchArgs a;
    Result r = build_mixer_args(plan, args, a);
    if (!r.ok()) return r;
    if (plan.shape.kind == MixerKind::Mamba) return launch_mamba_mixer(args.stream.handle, a);
    return launch_gdn_mixer(args.stream.handle, a);
}

Result mixer_chunk_op(Device& /*device*/, const MixerPlan& plan, const MixerArgs& args) {
    MixerLaunchArgs a;
    Result r = build_mixer_args(plan, args, a);
    if (!r.ok()) return r;
    if (plan.shape.kind == MixerKind::Mamba) return launch_mamba_mixer(args.stream.handle, a);
    return launch_gdn_mixer(args.stream.handle, a);
}

Result head_logits_op(Device& /*device*/, const HeadPlan& plan, const HeadArgs& args) {
    if (args.rows <= 0 || args.x == nullptr || args.logits == nullptr) return error("ampere head: invalid args");
    Result r = weight_resident(plan.weight, "head weight");
    if (!r.ok()) return r;
    const uint64_t need = head_scratch_bytes(plan, args.rows);
    if (need > 0 && (args.scratch.data == nullptr || args.scratch.bytes < need)) {
        return error("ampere head: scratch too small (need " + std::to_string(need) + " bytes)");
    }
    const float* in = args.x;
    if (plan.norm_w != nullptr) {
        float* nbuf = static_cast<float*>(args.scratch.data);
        NormLaunchArgs n;
        n.x = args.x;
        n.weight = plan.norm_w;
        n.out = nbuf;
        n.rows = args.rows;
        n.cols = plan.n_embd;
        n.x_stride = plan.n_embd;
        n.out_stride = plan.n_embd;
        n.eps = plan.norm_eps > 0.0f ? plan.norm_eps : 1e-6f;
        r = launch_rmsnorm(args.stream.handle, n);
        if (!r.ok()) return r;
        in = nbuf;
    }
    GemmLaunchArgs g;
    r = fill_gemm_weight(plan.weight, "head weight", g);
    if (!r.ok()) return r;
    g.x = in;
    g.x_stride = plan.n_embd;
    g.out = args.logits;
    g.out_stride = plan.n_vocab;
    g.rows = args.rows;
    g.bias = plan.bias;
    g.out_scale = plan.logit_scale > 0.0f ? plan.logit_scale : 1.0f;
    g.softcap = plan.softcap;
    g.out_bf16 = plan.output_bf16;
    return launch_gemm(args.stream.handle, g);
}

Result sample_draw_op(Device& /*device*/, const SamplePlan& plan, const SampleArgs& args) {
    if (args.logits == nullptr || args.tokens == nullptr || args.rows <= 0 || plan.n_vocab <= 0) {
        return error("ampere sample: invalid args");
    }
    if (plan.grammar != nullptr) return refused("ampere sample: grammar-constrained sampling is not implemented");
    SampleKernelArgs a;
    a.logits = args.logits;
    a.n_vocab = plan.n_vocab;
    a.rows = args.rows;
    a.greedy = plan.greedy;
    a.top_k = plan.top_k;
    a.top_p = plan.top_p;
    a.min_p = plan.min_p;
    a.temperature = plan.temperature;
    a.repetition_penalty = plan.repetition_penalty;
    a.penalty_last_n = plan.penalty_last_n;
    a.seed = plan.seed;
    a.logit_bias = plan.logit_bias;
    a.allow_mask = plan.allow_mask;
    a.tokens = args.tokens;
    a.history = args.history;
    a.history_len = args.history_len;
    a.row_seeds = args.row_seeds;
    a.row_counters = args.row_counters;
    a.top_ids = args.top_ids;
    a.n_top = args.top_ids != nullptr ? args.n_top : 0;
    a.scratch = static_cast<float*>(args.scratch.data);
    const bool greedy_mode = a.greedy || a.temperature <= 0.0f;
    const bool history_penalty =
        a.history != nullptr && a.repetition_penalty != 1.0f && a.history_len > 0;
    const bool need_scratch = !greedy_mode || a.top_ids != nullptr || a.n_top > 0 || history_penalty ||
                              a.top_k > 0 || a.top_p < 1.0f || a.min_p > 0.0f;
    if (need_scratch) {
        const uint64_t need = sample_scratch_bytes(plan, args.rows);
        if (args.scratch.data == nullptr || args.scratch.bytes < need) {
            return error("ampere sample: scratch too small (need " + std::to_string(need) + " bytes)");
        }
    }
    return launch_sample(args.stream.handle, a);
}

// ---- codec launch callbacks ----------------------------------------------------------------------------------

Result codec_quantize_act(Device& /*device*/, const QuantizeArgs& args) {
    if (args.x == nullptr || args.out == nullptr || args.rows <= 0 || args.cols <= 0) {
        return error("ampere quantize_act: invalid args");
    }
    QuantizeKernelArgs a;
    a.x = args.x;
    a.out = args.out;
    a.rows = args.rows;
    a.cols = args.cols;
    a.dst_fmt = args.dst_fmt;
    a.row_scales = args.row_scales;
    return launch_quantize_act(args.stream.handle, a, nullptr);
}

Result codec_dequantize_rows(Device& /*device*/, const DequantizeArgs& args) {
    if (args.src == nullptr || args.out == nullptr || args.rows <= 0 || args.cols <= 0) {
        return error("ampere dequantize_rows: invalid args");
    }
    DequantizeKernelArgs a;
    a.src = args.src;
    a.src_fmt = args.src_fmt;
    a.out = args.out;
    a.rows = args.rows;
    a.cols = args.cols;
    a.scales = nullptr;
    return launch_dequantize_rows(args.stream.handle, a);
}

Result codec_kv_encode(Device& /*device*/, const KvCacheView& kv, const float* src, int64_t cells, Stream stream) {
    if (src == nullptr || cells <= 0) return error("ampere kv_encode: invalid args");
    const int64_t width = static_cast<int64_t>(kv.n_kv) * kv.head_dim;
    KvEncodeKernelArgs a;
    a.kv = kv;
    a.cells = cells;
    a.cell0 = 0;
    // Codec layout matches the shared T3 scalar codec: K cells first, then V cells
    // ([2 * cells * n_kv * head_dim] floats).
    a.cell_stride_floats = width;
    a.src = src;
    a.is_key = true;
    Result r = launch_kv_encode(stream.handle, a);
    if (!r.ok()) return r;
    a.src = src + cells * width;
    a.is_key = false;
    return launch_kv_encode(stream.handle, a);
}

Result codec_kv_decode(Device& /*device*/, const KvCacheView& kv, float* dst, int64_t cells, Stream stream) {
    if (dst == nullptr || cells <= 0) return error("ampere kv_decode: invalid args");
    const int64_t width = static_cast<int64_t>(kv.n_kv) * kv.head_dim;
    KvDecodeKernelArgs a;
    a.kv = kv;
    a.cells = cells;
    a.cell0 = 0;
    a.cell_stride_floats = width;
    a.dst = dst;
    a.is_key = true;
    Result r = launch_kv_decode(stream.handle, a);
    if (!r.ok()) return r;
    a.dst = dst + cells * width;
    a.is_key = false;
    return launch_kv_decode(stream.handle, a);
}

}  // namespace basalt::backend::arch::ampere
