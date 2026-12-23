// src/models/qwen4exp/backend_ext_row.cu - the steps of a layer for one to four tokens, each launch doing what the ops
// of backend_ext_kernels.cu spread over several.  Every sum keeps its order and every product its rounding, so the bits
// are those of the batched ops.  Plain sm_60+ CUDA; every launch is a pure enqueue on the caller's stream.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "backend/common/expert_math.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"
#include "models/qwen4exp/backend_ext_reduce.cuh"
#include "models/qwen4exp/backend_ext_row.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using backend::QuantFormat;
using backend::Result;

Result err(const std::string& msg) { return backend::error("qwen4exp extension: " + msg); }
Result refused(const std::string& msg) { return backend::refused("qwen4exp extension: " + msg); }

Result launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return err(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- products ---------------------------------------------------------------------------------------------------

constexpr int kProductThreads = 128;
constexpr int kProductRows = kProductThreads / row::kRowThreads;   ///< rows of a block
constexpr int kLaneRows = kProductThreads / 32;                     ///< the same with one lane to a thread
constexpr int kFewRows = 512, kLongRow = 2048;                      ///< where one lane to a thread is faster
constexpr int kConvTaps = 4;

template <int P>
struct ProductsKernelArgs {
    RowProduct p[P];
    int end[P];      ///< one past each product's last block
    bool lanes[P];   ///< by_lanes
};

template <int V>
__device__ __forceinline__ void product_dot(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    switch (p.fmt) {
#define Q4_FORMAT_CASE(F) \
    case QuantFormat::F: return row::dot<QuantFormat::F>(w, x, p.cols, s);
        Q4_FORMAT_CASE(F32)
        Q4_FORMAT_CASE(F16)
        Q4_FORMAT_CASE(BF16)
        Q4_FORMAT_CASE(Q8_0)
        Q4_FORMAT_CASE(Q4_K)
        Q4_FORMAT_CASE(Q5_K)
        Q4_FORMAT_CASE(Q6_K)
        Q4_FORMAT_CASE(IQ2_XXS)
        Q4_FORMAT_CASE(IQ2_XS)
        Q4_FORMAT_CASE(IQ2_S)
        Q4_FORMAT_CASE(IQ3_XXS)
        Q4_FORMAT_CASE(IQ3_S)
        Q4_FORMAT_CASE(IQ4_NL)
        Q4_FORMAT_CASE(IQ4_XS)
        Q4_FORMAT_CASE(Q2_0)
#undef Q4_FORMAT_CASE
        default: break;
    }
}

bool by_lanes(const RowProduct& p) {
    using enum QuantFormat;
    return (p.post == RowPost::Plain || p.post == RowPost::ScaledSilu) && p.rows <= kFewRows && p.cols >= kLongRow &&
           (p.fmt == F32 || p.fmt == F16 || p.fmt == BF16 || p.fmt == Q8_0);
}

template <int V>
__device__ __forceinline__ void product_dot_lanes(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    switch (p.fmt) {
        case QuantFormat::F32: return row::dot_lanes<QuantFormat::F32>(w, x, p.cols, s);
        case QuantFormat::F16: return row::dot_lanes<QuantFormat::F16>(w, x, p.cols, s);
        case QuantFormat::BF16: return row::dot_lanes<QuantFormat::BF16>(w, x, p.cols, s);
        default: return row::dot_lanes<QuantFormat::Q8_0>(w, x, p.cols, s);
    }
}

/// Block `block` of a product with V tokens: kProductRows consecutive rows.  Posts that join rows give a warp all the
/// rows they join.
template <int V>
__device__ __forceinline__ void run_product(const RowProduct& p, int block, bool lanes) {
    const int tid = threadIdx.x;
    if (p.post == RowPost::SwiGlu) {
        const int i = block * kProductThreads + tid;
        if (i >= p.rows) return;
#pragma unroll
        for (int k = 0; k < V; ++k) p.out[k * p.out_stride + i] = math::silu(p.x[k * p.x_stride + i]) * p.aux[k * p.aux_stride + i];
        return;
    }
    const float* x[V];
#pragma unroll
    for (int k = 0; k < V; ++k) x[k] = p.x + p.token[k] * static_cast<int64_t>(p.x_stride);
    float s[V];
    if (lanes) {
        const int r = block * kLaneRows + (tid >> 5);
        product_dot_lanes(p, x, r < p.rows ? r : 0, s);
        if (r >= p.rows || (tid & 31) != 0) return;
#pragma unroll
        for (int k = 0; k < V; ++k) p.out[k * p.out_stride + r] = p.post == RowPost::ScaledSilu ? math::silu(s[k] * p.scale) : s[k];
        return;
    }
    const int i = block * kProductRows + tid / row::kRowThreads;
    int r = i;
    if (p.post == RowPost::ExpertPair) r = i / 2 + (i & 1) * (p.rows / 2);
    if (p.post == RowPost::HcMix) r = i / 4 + (i & 3) * (p.rows / 4);
    const bool live = i < p.rows;
    product_dot(p, x, live ? r : 0, s);
    const int lane = tid & 31;
    const bool lead = live && (tid & (row::kRowThreads - 1)) == 0;
#pragma unroll
    for (int k = 0; k < V; ++k) {
        float* out = p.out + k * p.out_stride;
        switch (p.post) {
            case RowPost::Plain:
                if (lead) out[r] = s[k];
                break;
            case RowPost::ScaledSilu:
                if (lead) out[r] = math::silu(s[k] * p.scale);
                break;
            case RowPost::GdnConv:
                if (lead) {
                    const float* w = p.aux + r * kConvTaps;
                    float* h = p.state + r * (kConvTaps - 1);
                    const float h0 = h[0], h1 = h[1], h2 = h[2];
                    float sum = fmaf(h0, w[0], 0.0f);
                    sum = fmaf(h1, w[1], sum);
                    sum = fmaf(h2, w[2], sum);
                    sum = fmaf(s[k], w[3], sum);
                    h[0] = h1, h[1] = h2, h[2] = s[k];
                    out[r] = math::silu(sum);
                }
                break;
            case RowPost::ExpertPair: {
                const float up = __shfl_down_sync(0xFFFFFFFFu, s[k], row::kRowThreads);
                if (lead && (i & 1) == 0) out[r] = backend::expert_math::silu(s[k]) * up;
                break;
            }
            case RowPost::HcMix: {
                const float v = lead ? p.aux[k * p.aux_stride + r] : 0.0f, g = math::sigmoid(s[k]);
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    sum = fmaf(__shfl_down_sync(0xFFFFFFFFu, v, 8 * c), __shfl_down_sync(0xFFFFFFFFu, g, 8 * c), sum);
                if (live && lane == 0) out[r] = sum * p.scale;
                break;
            }
            default: break;
        }
    }
}

/// Products of up to V tokens each.
template <int V, int P>
__global__ void row_products_kernel(ProductsKernelArgs<P> a) {
    int k = 0;
    while (static_cast<int>(blockIdx.x) >= a.end[k]) ++k;
    const RowProduct& p = a.p[k];
    const int block = static_cast<int>(blockIdx.x) - (k > 0 ? a.end[k - 1] : 0);
    if constexpr (V >= 4)
        if (p.tokens == 4) return run_product<4>(p, block, a.lanes[k]);
    if constexpr (V >= 3)
        if (p.tokens == 3) return run_product<3>(p, block, a.lanes[k]);
    if constexpr (V >= 2)
        if (p.tokens == 2) return run_product<2>(p, block, a.lanes[k]);
    run_product<1>(p, block, a.lanes[k]);
}

template <int V, int P>
void launch_products(const RowProductsArgs& args, const int* end, const bool* lanes) {
    ProductsKernelArgs<P> ka;
    for (int i = 0; i < args.count; ++i) ka.p[i] = args.products[i], ka.end[i] = end[i], ka.lanes[i] = lanes[i];
    static_assert(sizeof(ka) <= 4096, "a launch takes at most 4 KiB of arguments");
    row_products_kernel<V, P><<<static_cast<unsigned>(end[args.count - 1]), kProductThreads, 0,
                                static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
}

// ---- hyper-connections ------------------------------------------------------------------------------------------

template <int V>
struct HcOpenKernelArgs {
    RowHcOpenArgs token[V];
};

/// One block per token and stream.
template <int V>
__global__ void row_hc_open_kernel(HcOpenKernelArgs<V> args) {
    const RowHcOpenArgs& a = args.token[V == 1 ? 0 : blockIdx.y];
    const int c = blockIdx.x, N = a.n_embd;
    float* R = a.R + static_cast<int64_t>(c) * N;
    const float gw = a.inj != nullptr ? 2.0f * math::sigmoid(a.inj[c] / static_cast<float>(a.hc)) : 0.0f;
    const float sg = a.shared != nullptr ? math::sigmoid(a.shared_gate[0]) : 0.0f;
    constexpr int U = 8, kStep = 256;   // elements of a thread read at once, and their distance
    float part = 0.0f;
    for (int d0 = threadIdx.x; d0 < N; d0 += U * kStep) {
        float v[U], bo[U], in[U];
        const auto load = [&](float (&to)[U], const float* from) {
#pragma unroll
            for (int u = 0; u < U; ++u) to[u] = d0 + u * kStep < N ? from[d0 + u * kStep] : 0.0f;
        };
        load(v, R);
        if (a.inj != nullptr) {
#pragma unroll
            for (int u = 0; u < U; ++u) bo[u] = 0.0f;
            if (a.bo != nullptr) load(bo, a.bo);
            for (int k = 0; k < a.n_slots; ++k) {
                load(in, a.slots[k]);
#pragma unroll
                for (int u = 0; u < U; ++u) bo[u] = fmaf(a.weights[k], in[u], bo[u]);
            }
            if (a.shared != nullptr) {
                load(in, a.shared);
#pragma unroll
                for (int u = 0; u < U; ++u) bo[u] = __fadd_rn(bo[u], __fmul_rn(in[u], sg));
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                v[u] = fmaf(bo[u], gw, v[u]);
                if (d0 + u * kStep < N) R[d0 + u * kStep] = v[u];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) part = fmaf(v[u], v[u], part);
    }
    if (a.xn == nullptr) return;
    const float ss = block_sum_256(part);
    const float rs = math::rsqrt_f32(ss / static_cast<float>(N) + a.eps);
    const float* norm = a.norm + static_cast<int64_t>(c) * N;
    float* xn = a.xn + static_cast<int64_t>(c) * N;
    for (int d = threadIdx.x; d < N; d += blockDim.x) xn[d] = R[d] * norm[d] * rs;
}

// ---- GDN --------------------------------------------------------------------------------------------------------

struct RowGdnKernelArgs {
    RowGdnArgs a;
    const float* dt_bias;
    const float* ssm_a;
    const float* norm_w;
    int HK, HV;
    float state_size;   // not the template constant: a folded rsqrt has other bits than the device's
    float eps;
    bool gate_silu;
};

/// The 32 lanes' sum of squares of a head of S, lane l taking l, l + 32, ...
template <int S>
__device__ __forceinline__ float head_square_sum(const float* v) {
    float part = 0.0f;
#pragma unroll
    for (int j = 0; j < S; j += 32) {
        const float e = v[j + (threadIdx.x & 31)];
        part = fmaf(e, e, part);
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
    return __shfl_sync(0xFFFFFFFFu, part, 0);
}

/// One block per value head, one thread per state column.  The column stays in registers from the first token to the last.
template <int S>
__global__ void row_gdn_kernel(RowGdnKernelArgs k) {
    __shared__ float s_q[S], s_k[S], s_y[S];
    const int hh = blockIdx.x, kh = hh % k.HK, j = threadIdx.x;
    const RowGdnArgs& a = k.a;
    const int64_t C = static_cast<int64_t>(2 * k.HK + k.HV) * S, V = static_cast<int64_t>(k.HV) * S;
    const int64_t at = static_cast<int64_t>(hh) * S + j;
    float st[S];
#pragma unroll
    for (int r = 0; r < S; ++r) st[r] = a.state[r * V + at];
    for (int t = 0; t < a.tokens; ++t) {
        const float* h = a.h + t * C;
        const float* hq = h + static_cast<int64_t>(kh) * S;
        const float* hk = h + static_cast<int64_t>(k.HK + kh) * S;
        const float iq = math::rsqrt_f32(head_square_sum<S>(hq) + k.eps), ik = math::rsqrt_f32(head_square_sum<S>(hk) + k.eps);
        s_q[j] = hq[j] * iq;
        s_k[j] = hk[j] * ik;
        __syncthreads();
        const float v = h[static_cast<int64_t>(2 * k.HK) * S + at];
        const float gate = math::softplus(a.alpha[t * k.HV + hh] + k.dt_bias[hh]) * k.ssm_a[hh];
        const float decay = math::exp_f32(gate);
        const float be = math::sigmoid(a.beta[t * k.HV + hh]);
        float sk = 0.0f;
#pragma unroll
        for (int r = 0; r < S; ++r) sk = fmaf(st[r], s_k[r], sk);
        const float delta = (v - decay * sk) * be;
        float osum = 0.0f;
#pragma unroll
        for (int r = 0; r < S; ++r) {
            st[r] = fmaf(decay, st[r], s_k[r] * delta);
            osum = fmaf(st[r], s_q[r], osum);
        }
        s_y[j] = osum * math::rsqrt_f32(k.state_size);
        __syncthreads();
        const float scale = math::rsqrt_f32(head_square_sum<S>(s_y) / static_cast<float>(S) + k.eps);
        const float z = a.z[t * V + at];
        a.y[t * V + at] = ((s_y[j] * scale) * k.norm_w[j]) * (k.gate_silu ? math::silu(z) : math::sigmoid(z));
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < S; ++r) a.state[r * V + at] = st[r];
}

Result check_hc_open(const RowHcOpenArgs& args, const RowHcOpenArgs& first) {
    if (args.hc != first.hc) return err("row_hc_open: the tokens differ in shape");
    if (args.R == nullptr || args.hc <= 0 || args.n_embd <= 0 || args.n_slots < 0 || args.n_slots > kRowSlots)
        return err("row_hc_open: invalid arguments");
    if (args.inj != nullptr && args.bo == nullptr && args.n_slots == 0) return err("row_hc_open: no block output");
    for (int k = 0; k < args.n_slots; ++k)
        if (args.slots[k] == nullptr) return err("row_hc_open: null slot");
    if ((args.shared == nullptr) != (args.shared_gate == nullptr)) return err("row_hc_open: shared expert without its gate");
    if (args.xn != nullptr && args.norm == nullptr) return err("row_hc_open: null norm");
    return {};
}

}  // namespace

Result row_products_op(backend::Device&, const RowProductsArgs& args) {
    if (args.count == 0) return {};
    if (args.count < 0 || args.count > kRowProducts || args.products == nullptr) return err("row_products: invalid count");
    int end[kRowProducts], blocks = 0, most = 1;
    bool lanes[kRowProducts];
    for (int i = 0; i < args.count; ++i) {
        const RowProduct& p = args.products[i];
        if (p.rows <= 0 || p.x == nullptr || p.out == nullptr) return err("row_products: invalid product");
        if (p.tokens < 1 || p.tokens > kRowTokens) return refused("row_products: too many tokens");
        if (p.tokens > 1 && (p.x_stride % 4 != 0 || p.out_stride == 0)) return err("row_products: invalid strides");
        most = std::max(most, p.tokens);
        const bool needs_aux = p.post == RowPost::GdnConv || p.post == RowPost::HcMix || p.post == RowPost::SwiGlu;
        if (needs_aux && p.aux == nullptr) return err("row_products: missing second input");
        if (p.post == RowPost::GdnConv && p.state == nullptr) return err("row_products: missing convolution history");
        if ((p.post == RowPost::HcMix && p.rows % 4 != 0) || (p.post == RowPost::ExpertPair && p.rows % 2 != 0))
            return err("row_products: rows do not divide");
        if (p.post == RowPost::SwiGlu) {
            blocks += (p.rows + kProductThreads - 1) / kProductThreads;
        } else {
            if (!math::format_supported(p.fmt)) return refused("row_products: unsupported weight format");
            if (p.data == nullptr || p.cols <= 0 || p.cols % 32 != 0 || p.cols % math::block_elems(p.fmt) != 0)
                return refused("row_products: unsupported matrix shape");
            if (reinterpret_cast<uintptr_t>(p.data) % 16 != 0 || reinterpret_cast<uintptr_t>(p.x) % 16 != 0 ||
                p.row_bytes != math::row_bytes(p.fmt, p.cols))
                return err("row_products: misaligned input");
            const int n = by_lanes(p) ? kLaneRows : kProductRows;
            blocks += (p.rows + n - 1) / n;
        }
        lanes[i] = by_lanes(p);
        end[i] = blocks;
    }
    constexpr int kFew = 20;   // what one token's layer needs at most
    if (most == 1 && args.count <= kFew) launch_products<1, kFew>(args, end, lanes);
    else if (most <= 2) launch_products<2, kRowProducts>(args, end, lanes);
    else launch_products<kRowTokens, kRowProducts>(args, end, lanes);
    return launch_check("row_products");
}

Result row_hc_open_op(backend::Device&, const RowHcOpenArgs* tokens, int count) {
    if (tokens == nullptr || count < 1 || count > kRowTokens) return err("row_hc_open: invalid token count");
    for (int i = 0; i < count; ++i)
        if (Result r = check_hc_open(tokens[i], tokens[0]); !r.ok()) return r;
    const auto stream = static_cast<cudaStream_t>(tokens[0].stream.handle);
    const dim3 grid(static_cast<unsigned>(tokens[0].hc), static_cast<unsigned>(count));
    if (count == 1) {
        row_hc_open_kernel<1><<<grid, 256, 0, stream>>>({{tokens[0]}});
    } else {
        HcOpenKernelArgs<kRowTokens> ka;
        std::copy_n(tokens, count, ka.token);
        row_hc_open_kernel<kRowTokens><<<grid, 256, 0, stream>>>(ka);
    }
    return launch_check("row_hc_open");
}

Result row_gdn_op(backend::Device&, const GdnPlan& plan, const RowGdnArgs& args) {
    if (args.h == nullptr || args.z == nullptr || args.alpha == nullptr || args.beta == nullptr || args.state == nullptr ||
        args.y == nullptr || plan.norm_w == nullptr || plan.dt_bias == nullptr || plan.ssm_a == nullptr)
        return err("row_gdn: null argument");
    if (plan.k_heads <= 0 || plan.v_heads <= 0) return err("row_gdn: invalid heads");
    if (args.tokens < 1) return err("row_gdn: invalid token count");
    if (plan.state_size != 128) return refused("row_gdn: only a state size of 128 is supported");
    const RowGdnKernelArgs ka{args, plan.dt_bias, plan.ssm_a, plan.norm_w, plan.k_heads, plan.v_heads, static_cast<float>(plan.state_size),
                              plan.eps, plan.gate_silu};
    row_gdn_kernel<128><<<static_cast<unsigned>(plan.v_heads), 128, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("row_gdn");
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
