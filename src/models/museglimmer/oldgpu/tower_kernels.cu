// src/models/museglimmer/oldgpu/tower_kernels.cu - see tower_kernels.hpp.
#include "models/museglimmer/oldgpu/tower_kernels.hpp"

namespace basalt::models::museglimmer::oldgpu::tower {

namespace {

constexpr int kThreads = 128;
constexpr int kPatch = 14;

unsigned blocks(size_t n, unsigned b) { return static_cast<unsigned>((n + b - 1) / b); }

__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

// a block's sum (blockDim.x == kThreads)
__device__ __forceinline__ float block_sum(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += sh[i];
    return t;
}

// mean and 1 / sqrt(var + eps) of a row of W (biased variance, two passes)
__device__ __forceinline__ void row_stats(const float* x, int W, float eps, float& mean, float& inv, float* sh) {
    float s = 0.f;
    for (int c = threadIdx.x; c < W; c += kThreads) s += x[c];
    mean = block_sum(s, sh) / static_cast<float>(W);
    float q = 0.f;
    for (int c = threadIdx.x; c < W; c += kThreads) {
        const float d = x[c] - mean;
        q += d * d;
    }
    inv = 1.0f / sqrtf(block_sum(q, sh) / static_cast<float>(W) + eps);
}

__global__ void patch_rows_k(const uint8_t* a, const uint8_t* b, int gw, float* rows) {
    const int r = blockIdx.x, py = r / gw, px = r % gw, W = gw * kPatch;
    for (int i = threadIdx.x; i < kPatchRow; i += blockDim.x) {
        const int t = i / (3 * kPatch * kPatch), rem = i % (3 * kPatch * kPatch), c = rem / (kPatch * kPatch);
        const int y = (rem / kPatch) % kPatch, x = rem % kPatch;
        const uint8_t* f = t ? b : a;
        const float v = f[(static_cast<size_t>(py * kPatch + y) * W + px * kPatch + x) * 3 + c];
        rows[static_cast<size_t>(r) * kPatchRow + i] = (v - 127.5f) / 127.5f;
    }
}

// a row of x in shared memory, an output a thread
__global__ void product_k(const float* x, const float* w, float* y, int n_out, int n_in) {
    extern __shared__ float row[];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n_in;
    for (int c = threadIdx.x; c < n_in; c += blockDim.x) row[c] = xr[c];
    __syncthreads();
    for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
        const float* wr = w + static_cast<size_t>(o) * n_in;
        float s = 0.f;
        for (int c = 0; c < n_in; ++c) s += row[c] * wr[c];
        y[static_cast<size_t>(blockIdx.x) * n_out + o] = s;
    }
}

// one axis's two bilinear taps into a table of `side` entries for target index i of an axis of `size` (align_corners false,
// zero padding), in float as the reference computes them
__device__ __forceinline__ void taps(int i, int size, int side, int t[2], float w[2]) {
    const float src = (static_cast<float>(i) + 0.5f) * static_cast<float>(side) / static_cast<float>(size) - 0.5f;
    const float fl = floorf(src);
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const int raw = static_cast<int>(fl) + o;
        const float d = fabsf(src - fl - static_cast<float>(o));
        w[o] = fmaxf(1.0f - d, 0.0f) * (raw >= 0 && raw <= side - 1 ? 1.0f : 0.0f);
        t[o] = min(max(raw, 0), side - 1);
    }
}

__global__ void embed_k(const float* e, const int32_t* order, const float* table, int grid, const float* w, const float* b, float* x, int W, int gh, int gw,
                        float eps) {
    extern __shared__ float row[];
    __shared__ float sh[kThreads / 32];
    const int i = blockIdx.x, r = order[i];
    int ta[2], tb[2];
    float wa[2], wb[2];
    taps(r / gh, gw, grid, ta, wa);
    taps(r % gh, gh, grid, tb, wb);
    for (int c = threadIdx.x; c < W; c += kThreads) {
        float p = 0.f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int v = 0; v < 2; ++v) p += table[(static_cast<size_t>(ta[u]) * grid + tb[v]) * W + c] * (wa[u] * wb[v]);
        row[c] = e[static_cast<size_t>(r) * W + c] + p;
    }
    __syncthreads();
    float mean, inv;
    row_stats(row, W, eps, mean, inv, sh);
    for (int c = threadIdx.x; c < W; c += kThreads) x[static_cast<size_t>(i) * W + c] = (row[c] - mean) * inv * w[c] + b[c];
}

__global__ void layer_norm_k(const float* x, const float* w, const float* b, float* y, int W, int ld, float eps) {
    __shared__ float sh[kThreads / 32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * W;
    float mean, inv;
    row_stats(xr, W, eps, mean, inv, sh);
    for (int c = threadIdx.x; c < W; c += kThreads) y[static_cast<size_t>(blockIdx.x) * ld + c] = (xr[c] - mean) * inv * w[c] + b[c];
}

__global__ void turn_k(const float* g, const float* bq, const float* bk, const float* bv, const int32_t* order, const float* inv_freq, int gw, int r0, int heads,
                       float* q, float* k, float* v) {
    const int t = blockIdx.x, i = r0 + t, W = heads * kHead;
    const int r = order[i], prow = r / gw, pcol = r % gw;
    const float* x = g + static_cast<size_t>(t) * 3 * W;
    for (int j = threadIdx.x; j < 2 * heads * 48; j += blockDim.x) {
        const int part = j / (heads * 48), rem = j % (heads * 48), h = rem / 48, p = rem % 48;
        const int at = h * kHead + 2 * p;   // the file's pairs lie side by side (tower_kernels.hpp)
        const float* bias = part == 0 ? bq : bk;
        const float a = x[part * W + at] + bias[at], bb = x[part * W + at + 1] + bias[at + 1];
        const float ang = static_cast<float>(p < 24 ? pcol + 1 : prow + 1) * inv_freq[p % 24];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float* dst = (part == 0 ? q : k) + static_cast<size_t>(i) * W + at;
        dst[0] = a * cs - bb * sn;
        dst[1] = bb * cs + a * sn;
    }
    for (int j = threadIdx.x; j < W; j += blockDim.x) v[static_cast<size_t>(i) * W + j] = x[2 * W + j] + bv[j];
}

// A query row's head a block. The keys go by in tiles of kThreads: each thread scores one key, the tile's weights take the
// running maximum (an online softmax), and thread d adds the tile to value d of the sum.
__global__ void __launch_bounds__(kThreads) attend_k(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                                      const int32_t* __restrict__ range, int W, float* __restrict__ out) {
    __shared__ float qs[kHead], score[kThreads], acc[kHead], sh[kThreads / 32];
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int k0 = range[2 * i], k1 = range[2 * i + 1];
    const size_t head = static_cast<size_t>(h) * kHead;
    if (tid < kHead) qs[tid] = Q[static_cast<size_t>(i) * W + head + tid], acc[tid] = 0.f;
    __syncthreads();
    const float scale = 0.10206207261596575f;   // 96^-1/2
    float top = -INFINITY, sum = 0.f;           // the same in every thread
    for (int j0 = k0; j0 < k1; j0 += kThreads) {
        const int j = j0 + tid;
        float sc = -INFINITY;
        if (j < k1) {
            const float* kr = K + static_cast<size_t>(j) * W + head;
            float d = 0.f;
#pragma unroll 8
            for (int c = 0; c < kHead; ++c) d += qs[c] * kr[c];
            sc = d * scale;
        }
        // the tile's maximum
        float m = sc;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        __syncthreads();
        if ((tid & 31) == 0) sh[tid >> 5] = m;
        __syncthreads();
        float tile = sh[0];
#pragma unroll
        for (int w = 1; w < kThreads / 32; ++w) tile = fmaxf(tile, sh[w]);
        const float now = fmaxf(top, tile), keep = top == -INFINITY ? 0.f : __expf(top - now);
        const float wgt = j < k1 ? __expf(sc - now) : 0.f;
        score[tid] = wgt;
        const float part = block_sum(wgt, sh);   // syncs: score is whole behind it
        sum = sum * keep + part;
        top = now;
        if (tid < kHead) {
            float a = 0.f;
            const int n = min(kThreads, k1 - j0);
            const float* vr = V + static_cast<size_t>(j0) * W + head + tid;
            for (int t = 0; t < n; ++t) a += score[t] * vr[static_cast<size_t>(t) * W];
            acc[tid] = acc[tid] * keep + a;
        }
        __syncthreads();
    }
    if (tid < kHead) out[static_cast<size_t>(i) * W + head + tid] = sum > 0.f ? acc[tid] / sum : 0.f;
}

__global__ void add_bias_k(float* x, const float* g, const float* bias, int cols, int ld) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) x[static_cast<size_t>(r) * cols + c] += g[static_cast<size_t>(r) * ld + c] + bias[c];
}

__global__ void gelu_k(float* x, const float* bias, int cols) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float& v = x[static_cast<size_t>(r) * cols + c];
        v = gelu_erf(bias != nullptr ? v + bias[c] : v);
    }
}

// One pooled patch (pr, pc) of the (gh / pool) x (gw / pool) grid a block: the mean of its pool x pool patches' LayerNorm rows,
// summed in raster order, then times 1 / pool^2; pool 1 is the row itself.
__global__ void pool_shuffle_k(const float* x, const int32_t* at, const float* w, const float* b, int W, int gw, int pool, float eps, float* y) {
    extern __shared__ float acc[];
    __shared__ float sh[kThreads / 32];
    const int pw = gw / pool, pr = blockIdx.x / pw, pc = blockIdx.x % pw;
    const int m = (pr / 2) * (pw / 2) + pc / 2, q = (pr % 2) * 2 + pc % 2;
    for (int dy = 0; dy < pool; ++dy)
        for (int dx = 0; dx < pool; ++dx) {
            const float* xr = x + static_cast<size_t>(at[(pr * pool + dy) * gw + pc * pool + dx]) * W;
            float mean, inv;
            row_stats(xr, W, eps, mean, inv, sh);
            const bool first = dy == 0 && dx == 0;
            for (int c = threadIdx.x; c < W; c += kThreads) {
                const float v = (xr[c] - mean) * inv * w[c] + b[c];
                acc[c] = first ? v : acc[c] + v;
            }
        }
    const float scale = 1.0f / static_cast<float>(pool * pool);
    for (int c = threadIdx.x; c < W; c += kThreads) y[static_cast<size_t>(m) * 4 * W + static_cast<size_t>(c) * 4 + q] = pool == 1 ? acc[c] : acc[c] * scale;
}

__global__ void rms_k(float* x, int cols, float eps) {
    __shared__ float sh[kThreads / 32];
    float* xr = x + static_cast<size_t>(blockIdx.x) * cols;
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += kThreads) s += xr[c] * xr[c];
    const float inv = 1.0f / sqrtf(block_sum(s, sh) / static_cast<float>(cols) + eps);
    for (int c = threadIdx.x; c < cols; c += kThreads) xr[c] *= inv;
}

}  // namespace

void patch_rows(const uint8_t* a, const uint8_t* b, int gw, int n, float* rows, cudaStream_t s) {
    if (n > 0) patch_rows_k<<<n, kThreads, 0, s>>>(a, b, gw, rows);
}
void product(const float* x, const float* w, float* y, int rows, int n_out, int n_in, cudaStream_t s) {
    if (rows > 0) product_k<<<rows, kThreads, static_cast<size_t>(n_in) * sizeof(float), s>>>(x, w, y, n_out, n_in);
}
void embed(const float* e, const int32_t* order, const float* table, int grid, const float* w, const float* b, float* x, int n, int W, int gh, int gw, float eps,
           cudaStream_t s) {
    if (n > 0) embed_k<<<n, kThreads, static_cast<size_t>(W) * sizeof(float), s>>>(e, order, table, grid, w, b, x, W, gh, gw, eps);
}
void layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int W, int ld, float eps, cudaStream_t s) {
    if (rows > 0) layer_norm_k<<<rows, kThreads, 0, s>>>(x, w, b, y, W, ld, eps);
}
void turn(const float* g, const float* bq, const float* bk, const float* bv, const int32_t* order, const float* inv, int gw, int r0, int rows, int heads, float* q,
          float* k, float* v, cudaStream_t s) {
    if (rows > 0) turn_k<<<rows, kThreads, 0, s>>>(g, bq, bk, bv, order, inv, gw, r0, heads, q, k, v);
}
void attend(const float* q, const float* k, const float* v, const int32_t* range, int n, int heads, float* out, cudaStream_t s) {
    if (n > 0) attend_k<<<dim3(static_cast<unsigned>(n), static_cast<unsigned>(heads)), kThreads, 0, s>>>(q, k, v, range, heads * kHead, out);
}
void add_bias(float* x, const float* g, const float* bias, int rows, int cols, int ld, cudaStream_t s) {
    if (rows > 0) add_bias_k<<<rows, 256, 0, s>>>(x, g, bias, cols, ld);
}
void gelu(float* x, const float* bias, int rows, int cols, cudaStream_t s) {
    if (rows > 0) gelu_k<<<rows, 256, 0, s>>>(x, bias, cols);
}
void pool_shuffle(const float* x, const int32_t* at, const float* w, const float* b, int gh, int gw, int pool, int W, float eps, float* y, cudaStream_t s) {
    const int cells = (gh / pool) * (gw / pool);
    if (cells > 0) pool_shuffle_k<<<cells, kThreads, static_cast<size_t>(W) * sizeof(float), s>>>(x, at, w, b, W, gw, pool, eps, y);
}
void rms(float* x, int rows, int cols, float eps, cudaStream_t s) {
    if (rows > 0) rms_k<<<rows, kThreads, 0, s>>>(x, cols, eps);
}

}  // namespace basalt::models::museglimmer::oldgpu::tower
