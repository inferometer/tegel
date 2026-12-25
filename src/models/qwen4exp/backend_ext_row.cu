// src/models/qwen4exp/backend_ext_row.cu - the steps of a layer for one to four tokens, each launch doing what the ops
// of backend_ext_kernels.cu spread over several.  Every sum keeps its order and every product its rounding, so the bits
// are those of the batched ops.  Plain sm_60+ CUDA; every launch is a pure enqueue on the caller's stream.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/device.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"
#include "models/qwen4exp/backend_ext_reduce.cuh"
#include "oldgpu/row_lanes_q8.cuh"
#include "oldgpu/row_tile.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace row = basalt::oldgpu::row;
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
constexpr int kFewRowsNarrowLoads = 128;                            ///< the same where a narrow load costs as much as a wide one
constexpr int kShortRow = 512;                                      ///< up to here the weights are not read ahead
constexpr int kConvTaps = 4;
constexpr int kFew = 20;                                              ///< products of a launch: what one token's layer needs at most

template <int P>
struct ProductsKernelArgs {
    RowProduct p[P];
    int end[P];      ///< one past each product's last block
    bool lanes[P];   ///< by_lanes
};

template <bool Ahead, int V>
__device__ __forceinline__ void product_dot(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    // One token's Q8_0 rows before sm_70: alone dot()'s tile is the faster form, among all the types of this kernel the slower.
    if constexpr (row::kBeforeSm70 && V == 1) {
        if (p.fmt == QuantFormat::Q8_0)
            return p.as_bf16 ? row::dot_spans<QuantFormat::Q8_0, Ahead, true>(w, x, p.cols, s)
                             : row::dot_spans<QuantFormat::Q8_0, Ahead, false>(w, x, p.cols, s);
    }
    if (p.as_bf16)
        return p.fmt == QuantFormat::Q8_0 ? row::dot<QuantFormat::Q8_0, Ahead, true>(w, x, p.cols, s)
                                          : row::dot<QuantFormat::Q6_K, Ahead, true>(w, x, p.cols, s);
    switch (p.fmt) {
#define Q4_FORMAT_CASE(F) \
    case QuantFormat::F: return row::dot<QuantFormat::F, Ahead>(w, x, p.cols, s);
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

bool by_lanes(const RowProduct& p, int few_rows) {
    using enum QuantFormat;
    return (p.post == RowPost::Plain || p.post == RowPost::ScaledSilu) && p.rows <= few_rows && p.cols >= kLongRow &&
           (p.fmt == F32 || p.fmt == F16 || p.fmt == BF16 || p.fmt == Q8_0);
}

template <int V>
__device__ __forceinline__ void product_dot_lanes(const RowProduct& p, const float* const (&x)[V], int r, float (&s)[V]) {
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(r) * p.row_bytes;
    switch (p.fmt) {
        case QuantFormat::F32: return row::dot_lanes<QuantFormat::F32>(w, x, p.cols, s);
        case QuantFormat::F16: return row::dot_lanes<QuantFormat::F16>(w, x, p.cols, s);
        case QuantFormat::BF16: return row::dot_lanes<QuantFormat::BF16>(w, x, p.cols, s);
        default:
            return p.as_bf16 ? row::dot_lanes<QuantFormat::Q8_0, true>(w, x, p.cols, s) : row::dot_lanes<QuantFormat::Q8_0>(w, x, p.cols, s);
    }
}

constexpr int kAnyFormat = -1;

/// Block `block` of a product with V tokens: kProductRows consecutive rows.  Posts that join rows give a warp all the
/// rows they join.  Only: the product's format where the kernel knows it, Round: its as_bf16.
template <int V, bool Ahead, int Only = kAnyFormat, bool Round = false>
__device__ __forceinline__ void run_product(const RowProduct& p, int block, bool lanes) {
    const int tid = threadIdx.x;
    if (p.post == RowPost::SwiGlu || p.post == RowPost::Copy) {
        const int i = block * kProductThreads + tid;
        if (i >= p.rows) return;
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const float v = p.x[k * p.x_stride + i];
            p.out[k * p.out_stride + i] = p.post == RowPost::Copy ? v : math::silu(v) * p.aux[k * p.aux_stride + i];
        }
        return;
    }
    const float* x[V];
#pragma unroll
    for (int k = 0; k < V; ++k) x[k] = p.x + p.token[k] * static_cast<int64_t>(p.x_stride);
    float s[V];
    if (lanes) {
        const int r = block * kLaneRows + (tid >> 5);
        if constexpr (Only == kAnyFormat) product_dot_lanes(p, x, r < p.rows ? r : 0, s);
        else if constexpr (row::kBlockElems<static_cast<QuantFormat>(Only)> == 1)
            row::dot_lanes<static_cast<QuantFormat>(Only)>(static_cast<const uint8_t*>(p.data) + (r < p.rows ? r : 0) * p.row_bytes, x, p.cols, s);
        if (r >= p.rows || (tid & 31) != 0) return;
#pragma unroll
        for (int k = 0; k < V; ++k) p.out[k * p.out_stride + r] = p.post == RowPost::ScaledSilu ? math::silu(s[k] * p.scale) : s[k];
        return;
    }
    const int i = block * kProductRows + tid / row::kRowThreads;
    int r = i;
    if (p.post == RowPost::HcMix) r = i / 4 + (i & 3) * (p.rows / 4);
    const bool live = i < p.rows;
    if constexpr (Only == kAnyFormat) product_dot<Ahead>(p, x, live ? r : 0, s);
    else row::dot<static_cast<QuantFormat>(Only), Ahead, Round>(static_cast<const uint8_t*>(p.data) + (live ? r : 0) * p.row_bytes, x, p.cols, s);
    const int lane = tid & 31;
    const bool lead = live && (tid & (row::kRowThreads - 1)) == 0;
    if (p.post == RowPost::GdnConv) {
        if (!lead) return;
        const float* w = p.aux + r * kConvTaps;
        const float* h = p.state + r * (kConvTaps - 1);
        float h0 = h[0], h1 = h[1], h2 = h[2];
#pragma unroll
        for (int k = 0; k < V; ++k) {
            float sum = fmaf(h0, w[0], 0.0f);
            sum = fmaf(h1, w[1], sum);
            sum = fmaf(h2, w[2], sum);
            sum = fmaf(s[k], w[3], sum);
            h0 = h1, h1 = h2, h2 = s[k];
            p.out[k * p.out_stride + r] = math::silu(sum);
            if (p.raw != nullptr) p.raw[k * p.out_stride + r] = s[k];
        }
        float* to = (p.state_out != nullptr ? p.state_out : p.state) + r * (kConvTaps - 1);
        to[0] = h0, to[1] = h1, to[2] = h2;
        return;
    }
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
template <int V, int P, bool Ahead>
__global__ void row_products_kernel(ProductsKernelArgs<P> a) {
    int k = 0;
    while (static_cast<int>(blockIdx.x) >= a.end[k]) ++k;
    const RowProduct& p = a.p[k];
    const int block = static_cast<int>(blockIdx.x) - (k > 0 ? a.end[k - 1] : 0);
    if constexpr (V >= 4)
        if (p.tokens == 4) return run_product<4, Ahead>(p, block, a.lanes[k]);
    if constexpr (V >= 3)
        if (p.tokens == 3) return run_product<3, Ahead>(p, block, a.lanes[k]);
    if constexpr (V >= 2)
        if (p.tokens == 2) return run_product<2, Ahead>(p, block, a.lanes[k]);
    run_product<1, Ahead>(p, block, a.lanes[k]);
}

template <int V, int P, bool Ahead>
void launch_products(const RowProductsArgs& args, const int* end, const bool* lanes) {
    ProductsKernelArgs<P> ka;
    for (int i = 0; i < args.count; ++i) ka.p[i] = args.products[i], ka.end[i] = end[i], ka.lanes[i] = lanes[i];
    static_assert(sizeof(ka) <= 4096, "a launch takes at most 4 KiB of arguments");
    row_products_kernel<V, P, Ahead><<<static_cast<unsigned>(end[args.count - 1]), kProductThreads, 0,
                                       static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
}

/// Whether dot_lanes_q8 takes a product.
bool long_q8(const RowProduct& p) {
    return p.fmt == QuantFormat::Q8_0 && (p.post == RowPost::Plain || p.post == RowPost::ScaledSilu) && p.cols >= kLongRow &&
           p.cols % row::LaneSpanQ8::kElems == 0;
}

/// One token's products before sm_70 where all but the long Q8_0 rows have one format: that format's decoder, dot_lanes_q8 and
/// no other.  A thread of row_products_kernel has the registers of the format that needs the most, so fewer of its blocks run
/// at once.
template <int Only, bool Ahead, bool Round>
__global__ void row_format_kernel(ProductsKernelArgs<kFew> a) {
    if constexpr (row::kBeforeSm70) {
        int k = 0, before = 0;
        while (static_cast<int>(blockIdx.x) >= a.end[k]) before = a.end[k++];
        const RowProduct& p = a.p[k];
        const int block = static_cast<int>(blockIdx.x) - before;
        if (!(p.fmt == QuantFormat::Q8_0 && a.lanes[k])) {
            if constexpr (Only != kAnyFormat) run_product<1, Ahead, Only, Round>(p, block, a.lanes[k]);
            return;
        }
        const int r = block * kLaneRows + (threadIdx.x >> 5);
        if (r >= p.rows) return;
        const uint8_t* w = static_cast<const uint8_t*>(p.data) + r * p.row_bytes;
        const float* x = p.x + p.token[0] * static_cast<int64_t>(p.x_stride);
        const float s = p.as_bf16 ? row::dot_lanes_q8<true>(w, x, p.cols) : row::dot_lanes_q8<false>(w, x, p.cols);
        if ((threadIdx.x & 31) == 0) p.out[r] = p.post == RowPost::ScaledSilu ? math::silu(s * p.scale) : s;
    }
}

/// Launches them; false for products that row_products_kernel must take.
bool launch_one_format(const RowProductsArgs& args, const bool* lanes) {
    if (args.count > kFew) return false;
    ProductsKernelArgs<kFew> ka;
    int blocks = 0;
    bool ahead = false;
    const RowProduct* other = nullptr;
    for (int i = 0; i < args.count; ++i) {
        const RowProduct& p = args.products[i];
        if (p.tokens != 1 || p.post == RowPost::SwiGlu || p.post == RowPost::Copy) return false;
        const bool q8 = long_q8(p);
        if (!q8) {
            if (other != nullptr && (other->fmt != p.fmt || other->as_bf16 != p.as_bf16)) return false;
            if (p.fmt == QuantFormat::Q8_0 && lanes[i]) return false;   // the kernel reads lanes of Q8_0 as dot_lanes_q8's
            other = &p;
            ahead |= p.cols > kShortRow;
        }
        ka.lanes[i] = q8 || lanes[i];
        const int n = ka.lanes[i] ? kLaneRows : kProductRows;
        ka.p[i] = p, ka.end[i] = blocks += (p.rows + n - 1) / n;
    }
    const auto start = [&]<int Only, bool Round>() {
        const auto stream = static_cast<cudaStream_t>(args.stream.handle);
        if constexpr (Only != kAnyFormat) {
            if (ahead) {
                row_format_kernel<Only, true, Round><<<static_cast<unsigned>(blocks), kProductThreads, 0, stream>>>(ka);
                return true;
            }
        }
        row_format_kernel<Only, false, Round><<<static_cast<unsigned>(blocks), kProductThreads, 0, stream>>>(ka);
        return true;
    };
    if (other == nullptr) return start.template operator()<kAnyFormat, false>();
    const bool round = other->as_bf16;
    switch (other->fmt) {   // the formats of the quants' dense matrices
#define Q4_ONLY(F, Round) start.template operator()<static_cast<int>(QuantFormat::F), Round>()
        case QuantFormat::F32: return Q4_ONLY(F32, false);
        case QuantFormat::BF16: return Q4_ONLY(BF16, false);
        case QuantFormat::Q8_0: return round ? Q4_ONLY(Q8_0, true) : Q4_ONLY(Q8_0, false);
        case QuantFormat::Q6_K: return round ? Q4_ONLY(Q6_K, true) : Q4_ONLY(Q6_K, false);
        case QuantFormat::Q5_K: return Q4_ONLY(Q5_K, false);
        case QuantFormat::Q4_K: return Q4_ONLY(Q4_K, false);
#undef Q4_ONLY
        default: return false;
    }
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

/// One token's update of a state column, which is all of a thread's: S registers.  s_k and with Out s_q get the head norms
/// of k and q.  Returns the column's product with q.
template <int S, bool Out>
__device__ __forceinline__ float advance_column(float (&st)[S], const float* h, int HK, int hh, float alpha, float beta, float dt_bias,
                                                float ssm_a, float eps, float* s_q, float* s_k) {
    const int kh = hh % HK, j = threadIdx.x;
    if constexpr (Out) {
        const float* hq = h + static_cast<int64_t>(kh) * S;
        s_q[j] = hq[j] * math::rsqrt_f32(head_square_sum<S>(hq) + eps);
    }
    const float* hk = h + static_cast<int64_t>(HK + kh) * S;
    s_k[j] = hk[j] * math::rsqrt_f32(head_square_sum<S>(hk) + eps);
    __syncthreads();
    const float v = h[static_cast<int64_t>(2 * HK + hh) * S + j];
    const float gate = math::softplus(alpha + dt_bias) * ssm_a;
    const float decay = math::exp_f32(gate);
    float sk = 0.0f;
#pragma unroll
    for (int r = 0; r < S; ++r) sk = fmaf(st[r], s_k[r], sk);
    const float delta = (v - decay * sk) * math::sigmoid(beta);
    float osum = 0.0f;
#pragma unroll
    for (int r = 0; r < S; ++r) {
        st[r] = fmaf(decay, st[r], s_k[r] * delta);
        if constexpr (Out) osum = fmaf(st[r], s_q[r], osum);
    }
    return osum;
}

/// One block per value head, one thread per state column.
template <int S>
__global__ void row_gdn_kernel(RowGdnKernelArgs k) {
    __shared__ float s_q[S], s_k[S], s_y[S];
    const int hh = blockIdx.x, j = threadIdx.x;
    const RowGdnArgs& a = k.a;
    const int64_t C = static_cast<int64_t>(2 * k.HK + k.HV) * S, V = static_cast<int64_t>(k.HV) * S;
    const int64_t at = static_cast<int64_t>(hh) * S + j;
    float st[S];
#pragma unroll
    for (int r = 0; r < S; ++r) st[r] = a.state[r * V + at];
    for (int t = 0; t < a.tokens; ++t) {
        const float osum = advance_column<S, true>(st, a.h + t * C, k.HK, hh, a.alpha[t * k.HV + hh], a.beta[t * k.HV + hh],
                                                   k.dt_bias[hh], k.ssm_a[hh], k.eps, s_q, s_k);
        s_y[j] = osum * math::rsqrt_f32(k.state_size);
        __syncthreads();
        const float scale = math::rsqrt_f32(head_square_sum<S>(s_y) / static_cast<float>(S) + k.eps);
        const float z = a.z[t * V + at];
        a.y[t * V + at] = ((s_y[j] * scale) * k.norm_w[j]) * (k.gate_silu ? math::silu(z) : math::sigmoid(z));
        __syncthreads();
    }
    float* to = a.state_out != nullptr ? a.state_out : a.state;
#pragma unroll
    for (int r = 0; r < S; ++r) to[r * V + at] = st[r];
}

// ---- windows cut short ------------------------------------------------------------------------------------------

struct GdnKeepKernelArgs {
    RowGdnKeepArgs a;
    const float* dt_bias[kKeepLayers];
    const float* ssm_a[kKeepLayers];
    int HK, HV;
    float eps;
};

/// One block per value head and layer.
template <int S>
__global__ void row_gdn_keep_kernel(GdnKeepKernelArgs k) {
    __shared__ float s_k[S];
    const RowGdnKeepArgs& a = k.a;
    const int hh = blockIdx.x, l = blockIdx.y;
    const int64_t C = static_cast<int64_t>(2 * k.HK + k.HV) * S, V = static_cast<int64_t>(k.HV) * S;
    const int64_t at = static_cast<int64_t>(hh) * S + threadIdx.x, log = l * a.log_stride;
    const float* from = a.before + l * a.state_stride;
    float* to = a.state + l * a.state_stride;
    float st[S];
#pragma unroll
    for (int r = 0; r < S; ++r) st[r] = from[r * V + at];
    for (int t = 0; t < a.kept; ++t) {
        advance_column<S, false>(st, a.h + log + t * C, k.HK, hh, a.alpha[log + t * k.HV + hh], a.beta[log + t * k.HV + hh],
                                 k.dt_bias[l][hh], k.ssm_a[l][hh], k.eps, nullptr, s_k);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < S; ++r) to[r * V + at] = st[r];
    constexpr int H = kConvTaps - 1;
    for (int64_t c = at; c < C; c += V)   // the convolution's channels, shared out over the blocks
        for (int i = 0; i < H; ++i) {
            const int n = a.kept + i;
            to[S * V + c * H + i] = n < H ? from[S * V + c * H + n] : a.raw[log + (n - H) * C + c];
        }
}

constexpr int kHistoryDepth = 16;

__global__ void row_history_keep_kernel(RowHistoryKeepArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.channels) return;
    const float* before = a.before + static_cast<int64_t>(c) * a.depth;
    float* history = a.history + static_cast<int64_t>(c) * a.depth;
    float v[kHistoryDepth];
    for (int i = 0; i < a.depth; ++i) {
        const int n = a.kept + i;
        v[i] = n < a.depth ? before[n] : history[n - a.tokens];
    }
    for (int i = 0; i < a.depth; ++i) history[i] = v[i];
}

constexpr int kBestShare = 16;   // values of a row each thread reads

/// The keys before any block. Cards before sm_70 leave a memset to the copy engine, where it waits behind the experts on their way.
__global__ void row_best_none_kernel(RowBestArgs a) { reinterpret_cast<unsigned long long*>(a.best)[threadIdx.x] = 0; }

/// Blocks reduce a stretch of a row each and meet in best[r], read as one 64-bit key: the value's order above, the index
/// reversed below, so that the highest key is the highest value at its first index. row_best_done turns keys into pairs.
__global__ void row_best_kernel(RowBestArgs a) {
    const int stretch = blockDim.x * kBestShare, per_row = (a.cols + stretch - 1) / stretch;
    const int row = blockIdx.x / per_row, from = (blockIdx.x % per_row) * stretch + threadIdx.x;
    const float* x = a.x + static_cast<int64_t>(row) * a.cols;
    unsigned long long key = 0;
    for (int k = 0; k < kBestShare; ++k) {
        const int i = from + k * static_cast<int>(blockDim.x);
        if (i >= a.cols) break;
        const unsigned bits = __float_as_uint(x[i] + 0.0f);
        const unsigned order = (bits >> 31) != 0 ? ~bits : bits | 0x80000000u;
        const bool finite = (bits & 0x7f800000u) != 0x7f800000u;
        const unsigned long long mine = finite ? (static_cast<unsigned long long>(order) << 32) | static_cast<unsigned>(~i) : ~0ull;
        key = mine > key ? mine : key;
    }
    __shared__ unsigned long long shared[256];
    shared[threadIdx.x] = key;
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < half && shared[threadIdx.x + half] > shared[threadIdx.x]) shared[threadIdx.x] = shared[threadIdx.x + half];
    }
    if (threadIdx.x == 0) atomicMax(reinterpret_cast<unsigned long long*>(a.best + row), shared[0]);
}

__global__ void row_best_done_kernel(RowBestArgs a) {
    RowBest& b = a.best[threadIdx.x];
    const unsigned long long key = *reinterpret_cast<const unsigned long long*>(&b);
    const unsigned order = static_cast<unsigned>(key >> 32);
    b.value = __uint_as_float((order >> 31) != 0 ? order & 0x7fffffffu : ~order);
    b.index = key == ~0ull ? -1 : static_cast<int32_t>(~static_cast<unsigned>(key));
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

Result row_products_op(backend::Device& device, const RowProductsArgs& args) {
    if (args.count == 0) return {};
    if (args.count < 0 || args.count > kRowProducts || args.products == nullptr) return err("row_products: invalid count");
    int end[kRowProducts], blocks = 0, most = 1, widest = 0;
    bool lanes[kRowProducts];
    const int few_rows = device.caps().cc_major < 7 ? kFewRowsNarrowLoads : kFewRows;
    for (int i = 0; i < args.count; ++i) {
        const RowProduct& p = args.products[i];
        if (p.rows <= 0 || p.x == nullptr || p.out == nullptr) return err("row_products: invalid product");
        if (p.tokens < 1 || p.tokens > kRowTokens) return refused("row_products: too many tokens");
        if (p.tokens > 1 && (p.x_stride % 4 != 0 || p.out_stride == 0)) return err("row_products: invalid strides");
        most = std::max(most, p.tokens);
        const bool needs_aux = p.post == RowPost::GdnConv || p.post == RowPost::HcMix || p.post == RowPost::SwiGlu;
        if (needs_aux && p.aux == nullptr) return err("row_products: missing second input");
        if (p.post == RowPost::GdnConv && p.state == nullptr) return err("row_products: missing convolution history");
        if (p.post == RowPost::HcMix && p.rows % 4 != 0)
            return err("row_products: rows do not divide");
        lanes[i] = false;
        if (p.post == RowPost::SwiGlu || p.post == RowPost::Copy) {
            blocks += (p.rows + kProductThreads - 1) / kProductThreads;
        } else {
            if (!math::format_supported(p.fmt) || (p.as_bf16 && !rounds_to_bf16(p.fmt)))
                return refused("row_products: unsupported weight format");
            if (p.data == nullptr || p.cols <= 0 || p.cols % 32 != 0 || p.cols % math::block_elems(p.fmt) != 0)
                return refused("row_products: unsupported matrix shape");
            if (reinterpret_cast<uintptr_t>(p.data) % 16 != 0 || reinterpret_cast<uintptr_t>(p.x) % 16 != 0 ||
                p.row_bytes != math::row_bytes(p.fmt, p.cols))
                return err("row_products: misaligned input");
            lanes[i] = by_lanes(p, few_rows);
            const int n = lanes[i] ? kLaneRows : kProductRows;
            widest = std::max(widest, p.cols);
            blocks += (p.rows + n - 1) / n;
        }
        end[i] = blocks;
    }
    if (device.caps().cc_major < 7 && launch_one_format(args, lanes)) return launch_check("row_products");
    const auto launch = [&]<bool Ahead>() {
        if (most == 1 && args.count <= kFew) launch_products<1, kFew, Ahead>(args, end, lanes);
        else if (most <= 2) launch_products<2, kRowProducts, Ahead>(args, end, lanes);
        else launch_products<kRowTokens, kRowProducts, Ahead>(args, end, lanes);
    };
    if (widest > kShortRow) launch.template operator()<true>();
    else launch.template operator()<false>();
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

Result row_gdn_keep_op(backend::Device&, const RowGdnKeepArgs& args) {
    if (args.plans == nullptr || args.before == nullptr || args.state == nullptr || args.before == args.state || args.h == nullptr ||
        args.raw == nullptr || args.alpha == nullptr || args.beta == nullptr)
        return err("row_gdn_keep: invalid argument");
    if (args.layers < 1 || args.layers > kKeepLayers || args.kept < 1 || args.kept > kRowTokens)
        return err("row_gdn_keep: invalid counts");
    const GdnPlan& p = *args.plans[0];
    if (p.state_size != 128 || p.conv_kernel != kConvTaps) return refused("row_gdn_keep: unsupported shape");
    GdnKeepKernelArgs ka;
    ka.a = args;
    ka.HK = p.k_heads, ka.HV = p.v_heads, ka.eps = p.eps;
    for (int l = 0; l < args.layers; ++l) ka.dt_bias[l] = args.plans[l]->dt_bias, ka.ssm_a[l] = args.plans[l]->ssm_a;
    const dim3 grid(static_cast<unsigned>(p.v_heads), static_cast<unsigned>(args.layers));
    row_gdn_keep_kernel<128><<<grid, 128, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("row_gdn_keep");
}

Result row_history_keep_op(backend::Device&, const RowHistoryKeepArgs& args) {
    if (args.before == nullptr || args.history == nullptr || args.channels <= 0 || args.depth > kHistoryDepth ||
        args.tokens > args.depth || args.kept < 0 || args.kept > args.tokens)
        return err("row_history_keep: invalid argument");
    const unsigned blocks = static_cast<unsigned>((args.channels + 255) / 256);
    row_history_keep_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(args);
    return launch_check("row_history_keep");
}

Result row_best_op(backend::Device& device, const RowBestArgs& args) {
    if (args.x == nullptr || args.best == nullptr || args.rows <= 0 || args.rows > kRowTokens || args.cols <= 0 ||
        reinterpret_cast<uintptr_t>(args.best) % sizeof(unsigned long long) != 0)
        return err("row_best: invalid argument");
    const auto stream = static_cast<cudaStream_t>(args.stream.handle);
    const unsigned per_row = static_cast<unsigned>((args.cols + 256 * kBestShare - 1) / (256 * kBestShare));
    if (device.caps().cc_major < 7) row_best_none_kernel<<<1, static_cast<unsigned>(args.rows), 0, stream>>>(args);
    else if (cudaMemsetAsync(args.best, 0, static_cast<size_t>(args.rows) * sizeof(RowBest), stream) != cudaSuccess) return launch_check("row_best");
    row_best_kernel<<<per_row * static_cast<unsigned>(args.rows), 256, 0, stream>>>(args);
    row_best_done_kernel<<<1, static_cast<unsigned>(args.rows), 0, stream>>>(args);
    return launch_check("row_best");
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
