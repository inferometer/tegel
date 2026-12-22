// src/backend/common/zha/zha.cu - fork-owned old-GPU ZHA kernels, cache ownership and extension table.
//
// Ported from Basalt-Ada (https://github.com/KurrynDev13/Basalt-Ada) commit c9a6803ac,
// src/kernels/cuda/zha.cu and include/basalt/kernels/zha.hpp, MIT License,
// Copyright (c) 2026 Jesus Gulfo. See THIRD_PARTY_LICENSES and docs/oldgpu/ZHA.md.
//
// Portability: plain scalar/warp CUDA (float4/char4/uint4, __half<->float, __shfl_*_sync, __expf,
// fmaxf) with no tensor-core, cp.async, TMA, mbarrier, dp4a or __CUDA_ARCH__ gated intrinsics.
// BF16 output uses an explicit round-to-nearest-even bit conversion instead of __float2bfloat16 so
// the same source compiles and runs on sm_60/61/70/72/75/80/86. Errors are returned as Result; no
// exception escapes the public API.

#include "basalt/backend/stages/zha.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace basalt::backend::zha {
namespace {

constexpr int kWarps = 8;

__device__ __forceinline__ float4 read_row(const ZhaLayer& a, const uint8_t* row, int h, int lane) {
    const int off = a.ink ? h * 144 : h * 128;
    const int sc = a.ink ? off + 128 : a.heads * 128 + h * 4;
    const float d = __half2float(reinterpret_cast<const __half*>(row + sc)[lane >> 4]);
    const char4 x = reinterpret_cast<const char4*>(row + off)[lane];
    return make_float4(x.x * d, x.y * d, x.z * d, x.w * d);
}

__device__ __forceinline__ float4 add(float4 a, float4 b, float w) {
    return make_float4(a.x + b.x * w, a.y + b.y * w, a.z + b.z * w, a.w + b.w * w);
}

__device__ __forceinline__ float dot(float4 a, float4 b) {
    float s = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
    return __shfl_sync(0xffffffff, s, 0);
}

// Round-to-nearest-even float -> BF16 bits without cuda_bf16 intrinsics (works on sm_60+).
__device__ __forceinline__ uint16_t float_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Reuse a single staging allocation across layers. Only the causal recent tail and this call's
// new rows are staged. A checkpoint restore rebuilds completed summaries directly from the leaves.
__global__ void stage_rows_kernel(ZhaLayer a, const int32_t* pos, int rows) {
    const int start = max(0, (pos[0] + 1 - kRecent) / kChunk) * kChunk;
    const int i = start + static_cast<int>(blockIdx.x);
    if (i >= pos[0] + rows) return;
    const int row = a.row;
    const int slot = i % kRing;
    const bool hit = i < pos[0] && a.tags[slot] == i;
    for (int j = threadIdx.x; j < 2 * row / 16; j += blockDim.x) {
        const auto* src = (j < row / 16 ? a.k : a.v) + int64_t(i) * a.stride;
        reinterpret_cast<uint4*>(a.stage + size_t(i - start) * 2 * row)[j] =
            hit ? reinterpret_cast<const uint4*>(a.tail + size_t(slot) * 2 * row)[j]
                : reinterpret_cast<const uint4*>(src)[j % (row / 16)];
    }
}

// The prior tail is consumed before any row can overwrite it, even on a large prompt or rewind.
__global__ void remember_kernel(ZhaLayer a, const int32_t* pos, int rows) {
    const int start = max(0, (pos[0] + 1 - kRecent) / kChunk) * kChunk;
    const int i = pos[0] + max(0, rows - kRing) + static_cast<int>(blockIdx.x);
    const int slot = i % kRing;
    for (int j = threadIdx.x; j < a.row / 8; j += blockDim.x) {
        reinterpret_cast<uint4*>(a.tail + size_t(slot) * 2 * a.row)[j] =
            reinterpret_cast<const uint4*>(a.stage + size_t(i - start) * 2 * a.row)[j];
    }
    if (threadIdx.x == 0) a.tags[slot] = i;
}

__global__ void summarize_kernel(ZhaLayer a, const int32_t* pos, int rows) {
    const int first = pos ? pos[0] : 0;
    const int c = first / kChunk + static_cast<int>(blockIdx.x);
    if ((c + 1) * kChunk > first + rows) return;
    const int h = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool value = blockIdx.y != 0;
    const uint8_t* src = value ? a.v : a.k;
    float4 x{};
    for (int t = 0; t < kChunk; ++t) {
        x = add(x, read_row(a, src + int64_t(c * kChunk + t) * a.stride, h, lane), 1.f / kChunk);
    }
    auto* dst = reinterpret_cast<__half*>((value ? a.vs : a.ks) + size_t(c) * a.summary_stride) +
                h * kHeadDim + lane * 4;
    dst[0] = __float2half(x.x);
    dst[1] = __float2half(x.y);
    dst[2] = __float2half(x.z);
    dst[3] = __float2half(x.w);
}

__device__ __forceinline__ float4 summary(const uint8_t* base, int step, int c, int h, int lane) {
    const auto* p = reinterpret_cast<const __half*>(base + size_t(c) * step) + h * kHeadDim + lane * 4;
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

struct Sum {
    float m = -INFINITY, l = 0.f;
    float4 v{};
    __device__ __forceinline__ void push(float score, float4 x, float count = 1.f) {
        const float top = fmaxf(m, score);
        const float old = __expf(m - top), w = __expf(score - top);
        v = add(add(float4{}, v, old), x, w);
        l = l * old + count * w;
        m = top;
    }
};

__global__ void attend_rows_kernel(ZhaLayer a, ZhaQuery b) {
    const int r = static_cast<int>(blockIdx.x), head = static_cast<int>(blockIdx.y);
    const int h = head / (b.heads / a.heads);
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int qh = r * b.heads + head, pos = b.pos[r];
    const int first = max(0, (b.pos[0] + 1 - kRecent) / kChunk) * kChunk;
    const int far = max(0, (pos + 1 - kRecent) / kChunk);
    const int row = a.row;
    const float4 q = reinterpret_cast<const float4*>(b.q + qh * kHeadDim)[lane];
    Sum s;
    for (int i = far * kChunk + w; i <= pos; i += kWarps) {
        const uint8_t* kv = a.stage + size_t(i - first) * 2 * row;
        float score = dot(q, read_row(a, kv, h, lane)) * b.scale;
        if (b.rel && pos - i < 1024) {
            float bias = lane < 16 ? b.rel[qh * 16 + lane] * b.table[lane * 1024 + pos - i] : 0.f;
            for (int d = 8; d; d >>= 1) bias += __shfl_down_sync(0xffffffff, bias, d);
            score += __shfl_sync(0xffffffff, bias, 0);
        }
        s.push(score, read_row(a, kv + row, h, lane));
    }
    for (int begin = w * kSummaryGroup; begin < far; begin += kWarps * kSummaryGroup) {
        int best = -1;
        float top = -INFINITY;
        for (int i = begin; i < min(far, begin + kSummaryGroup); ++i) {
            const float score = dot(q, summary(a.ks, a.summary_stride, i, h, lane)) * b.scale;
            const bool win = best < 0 || score > top;
            const int other = win ? best : i;
            if (other >= 0) {
                s.push((win ? top : score) + kSummaryLogWeight, summary(a.vs, a.summary_stride, other, h, lane));
            }
            if (win) {
                top = score;
                best = i;
            }
        }
        for (int j = 0; j < kChunk; ++j) {
            const int64_t off = int64_t(best * kChunk + j) * a.stride;
            s.push(dot(q, read_row(a, a.k + off, h, lane)) * b.scale, read_row(a, a.v + off, h, lane));
        }
    }
    __shared__ float4 partial[kWarps][32];
    __shared__ float2 stats[kWarps];
    partial[w][lane] = s.v;
    if (!lane) stats[w] = make_float2(s.m, s.l);
    __syncthreads();
    if (w) return;
    if (b.sink) s.push(b.sink[qh], float4{});
    for (int i = 1; i < kWarps; ++i) {
        if (stats[i].y > 0) s.push(stats[i].x, partial[i][lane], stats[i].y);
    }
    float vals[] = {s.v.x, s.v.y, s.v.z, s.v.w};
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i, idx = qh * kHeadDim + d;
        float v = vals[i] / s.l;
        if (b.gate) v /= 1.f + expf(-b.gate[r * b.ld + head * kHeadDim + d]);
        if (b.bf16) {
            static_cast<uint16_t*>(b.bf16)[idx] = float_to_bf16_bits(v);
        } else {
            b.out[idx] = v;
        }
    }
}

Result check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return error(std::string("ZHA ") + what + ": " + cudaGetErrorString(e));
}

Result check_cuda(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return {};
    return error(std::string("ZHA ") + what + ": " + cudaGetErrorString(e));
}

Result launch_attend(const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream) {
    Result v = validate_query(layer, query, rows);
    if (!v.ok()) return v;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    stage_rows_kernel<<<static_cast<unsigned>(rows + kRecent + kChunk), 128, 0, st>>>(layer, query.pos, rows);
    Result r = check_launch("stage_rows launch");
    if (!r.ok()) return r;
    remember_kernel<<<static_cast<unsigned>(rows < kRing ? rows : kRing), 128, 0, st>>>(layer, query.pos, rows);
    r = check_launch("remember launch");
    if (!r.ok()) return r;
    summarize_kernel<<<dim3(static_cast<unsigned>(rows / kChunk + 1), 2), static_cast<unsigned>(32 * layer.heads), 0,
                       st>>>(layer, query.pos, rows);
    r = check_launch("summarize launch");
    if (!r.ok()) return r;
    attend_rows_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(query.heads)), kWarps * 32, 0, st>>>(
        layer, query);
    r = check_launch("attend_rows launch");
    if (!r.ok()) return r;
    return {};
}

}  // namespace

struct ZhaCache::Impl {
    void* host = nullptr;
    uint8_t* mapped = nullptr;
    uint8_t* stage = nullptr;
    std::vector<ZhaLayer> layers;
    int next = 0;
    int count = 0;
    int heads = 0;
    int64_t context = 0;
    uint64_t leaf_bytes = 0;
    uint64_t scratch_bytes = 0;
    bool ink = false;
    bool initialized = false;
};

ZhaCache::ZhaCache() noexcept = default;
ZhaCache::~ZhaCache() { (void)release(); }

Result ZhaCache::init(const ZhaConfig& cfg) {
    if (impl_ != nullptr) return error("ZHA cache already initialized (call release() first)");
    Result v = validate_config(cfg);
    if (!v.ok()) return v;

    int device = 0;
    Result r = check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    if (!r.ok()) return r;
    int can_map = 0, uva = 0;
    r = check_cuda(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device),
                   "cudaDeviceGetAttribute(CanMapHostMemory)");
    if (!r.ok()) return r;
    r = check_cuda(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, device),
                   "cudaDeviceGetAttribute(UnifiedAddressing)");
    if (!r.ok()) return r;
    if (!can_map || !uva) {
        return refused("ZHA requires mapped pinned host memory and unified addressing (device " +
                       std::to_string(device) + " lacks cudaDevAttrCanMapHostMemory/UnifiedAddressing)");
    }

    const uint64_t bytes = zha::leaf_bytes(cfg.ink, cfg.heads, cfg.layers, cfg.context);
    const uint64_t scratch = zha::scratch_bytes(cfg.ink, cfg.heads, cfg.layers);
    std::unique_ptr<Impl> impl(new (std::nothrow) Impl);
    if (!impl) return error("ZHA cache allocation failed");
    impl->leaf_bytes = bytes;
    impl->scratch_bytes = scratch;

    r = check_cuda(cudaHostAlloc(&impl->host, static_cast<size_t>(bytes), cudaHostAllocMapped), "cudaHostAlloc");
    if (!r.ok()) {
        r.message += " (" + std::to_string(bytes >> 20) + " MiB mapped pinned leaves)";
        return r;
    }
    cudaError_t e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl->mapped), impl->host, 0);
    if (e != cudaSuccess) {
        cudaFreeHost(impl->host);
        return error(std::string("ZHA cudaHostGetDevicePointer: ") + cudaGetErrorString(e));
    }
    e = cudaMalloc(reinterpret_cast<void**>(&impl->stage), static_cast<size_t>(scratch));
    if (e != cudaSuccess) {
        cudaFreeHost(impl->host);
        return error(std::string("ZHA cudaMalloc staging scratch (") + std::to_string(scratch) + " bytes): " +
                     cudaGetErrorString(e));
    }
    e = cudaMemset(impl->stage, 0xff, static_cast<size_t>(scratch));
    if (e != cudaSuccess) {
        cudaFree(impl->stage);
        cudaFreeHost(impl->host);
        return error(std::string("ZHA cudaMemset staging scratch: ") + cudaGetErrorString(e));
    }
    // Allocation/memset are plan-time; sync so tags are initialized before a non-blocking caller stream.
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        cudaFree(impl->stage);
        cudaFreeHost(impl->host);
        return error(std::string("ZHA staging init sync: ") + cudaGetErrorString(e));
    }
    try {
        impl->layers.resize(static_cast<size_t>(cfg.slots));
    } catch (...) {
        cudaFree(impl->stage);
        cudaFreeHost(impl->host);
        return error("ZHA slot table allocation failed");
    }
    impl->heads = cfg.heads;
    impl->count = cfg.layers;
    impl->context = cfg.context;
    impl->ink = cfg.ink;
    impl->initialized = true;
    impl_ = impl.release();
    return {};
}

Result ZhaCache::release() {
    if (impl_ == nullptr) return {};
    Impl* impl = impl_;
    impl_ = nullptr;
    cudaError_t free_stage = cudaSuccess, free_host = cudaSuccess;
    if (impl->stage != nullptr) free_stage = cudaFree(impl->stage);
    if (impl->host != nullptr) free_host = cudaFreeHost(impl->host);
    delete impl;
    if (free_stage != cudaSuccess) {
        return error(std::string("ZHA cudaFree staging scratch: ") + cudaGetErrorString(free_stage));
    }
    if (free_host != cudaSuccess) {
        return error(std::string("ZHA cudaFreeHost leaves: ") + cudaGetErrorString(free_host));
    }
    return {};
}

Result ZhaCache::bind(int slot, void* ks, void* vs, int summary_step_bytes, ZhaLayer& out_layer) {
    if (impl_ == nullptr || !impl_->initialized) return error("ZHA cache is not initialized");
    if (slot < 0 || static_cast<size_t>(slot) >= impl_->layers.size()) {
        return error("ZHA bind: slot " + std::to_string(slot) + " out of range 0.." +
                     std::to_string(impl_->layers.size() ? impl_->layers.size() - 1 : 0));
    }
    Result v = validate_bind(impl_->heads, ks, vs, summary_step_bytes);
    if (!v.ok()) return v;
    ZhaLayer& a = impl_->layers[static_cast<size_t>(slot)];
    if (a.k != nullptr) return error("ZHA bind: duplicate ZHA slot " + std::to_string(slot));
    if (impl_->next >= impl_->count) {
        return error("ZHA bind: all " + std::to_string(impl_->count) + " configured layers are already bound");
    }
    const int index = impl_->next++;
    const LeafLayout layout = leaf_layout(impl_->ink, impl_->heads, impl_->count, impl_->context, index);
    a = ZhaLayer{};
    a.k = impl_->mapped + layout.k_offset;
    a.v = impl_->mapped + layout.v_offset;
    a.stride = layout.stride;
    a.row = layout.row;
    a.ks = static_cast<uint8_t*>(ks);
    a.vs = static_cast<uint8_t*>(vs);
    a.summary_stride = summary_step_bytes * kChunk;
    a.heads = impl_->heads;
    a.ink = impl_->ink;
    a.stage = impl_->stage;
    // Per-layer tail block follows the shared staging buffer: scratch_bytes(layers=index) is the start of this
    // layer's ring/tag block (layers=0 is the shared staging size).
    a.tail = impl_->stage + zha::scratch_bytes(impl_->ink, impl_->heads, index);
    a.tags = reinterpret_cast<int32_t*>(a.tail + 2 * kRing * a.row);
    out_layer = a;
    return {};
}

Result ZhaCache::rebuild(int64_t positions, void* stream) const {
    if (impl_ == nullptr || !impl_->initialized) return error("ZHA cache is not initialized");
    Result v = validate_rebuild(positions, impl_->context);
    if (!v.ok()) return v;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    for (const ZhaLayer& a : impl_->layers) {
        if (a.k == nullptr) continue;
        Result r = check_cuda(cudaMemsetAsync(a.tags, 0xff, sizeof(int32_t) * kRing, st), "rebuild tag reset");
        if (!r.ok()) return r;
        if (positions >= kChunk) {
            const int chunks = static_cast<int>(completed_chunks(positions));
            summarize_kernel<<<dim3(static_cast<unsigned>(chunks), 2), static_cast<unsigned>(32 * a.heads), 0, st>>>(
                a, nullptr, static_cast<int>(positions));
            r = check_launch("rebuild summarize");
            if (!r.ok()) return r;
        }
    }
    return {};
}

Result ZhaCache::attend(const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream) const {
    if (impl_ == nullptr || !impl_->initialized) return error("ZHA cache is not initialized");
    Result v = validate_query(layer, query, rows);
    if (!v.ok()) return v;
    if (layer.stage != impl_->stage || layer.ink != impl_->ink || layer.heads != impl_->heads) {
        return error("ZHA attend: layer does not match this cache (stage/ink/heads)");
    }
    return launch_attend(layer, query, rows, stream);
}

bool ZhaCache::initialized() const { return impl_ != nullptr && impl_->initialized; }
bool ZhaCache::ink() const { return impl_ != nullptr && impl_->ink; }
int ZhaCache::heads() const { return impl_ != nullptr ? impl_->heads : 0; }
int ZhaCache::layers() const { return impl_ != nullptr ? impl_->count : 0; }
int ZhaCache::slots() const { return impl_ != nullptr ? static_cast<int>(impl_->layers.size()) : 0; }
int ZhaCache::bound() const { return impl_ != nullptr ? impl_->next : 0; }
int64_t ZhaCache::context() const { return impl_ != nullptr ? impl_->context : 0; }
uint64_t ZhaCache::leaf_bytes() const { return impl_ != nullptr ? impl_->leaf_bytes : 0; }
uint64_t ZhaCache::scratch_bytes() const { return impl_ != nullptr ? impl_->scratch_bytes : 0; }
uint8_t* ZhaCache::leaf_host() { return impl_ != nullptr ? static_cast<uint8_t*>(impl_->host) : nullptr; }
const uint8_t* ZhaCache::leaf_host() const {
    return impl_ != nullptr ? static_cast<const uint8_t*>(impl_->host) : nullptr;
}
uint8_t* ZhaCache::leaf_device() { return impl_ != nullptr ? impl_->mapped : nullptr; }
const uint8_t* ZhaCache::leaf_device() const { return impl_ != nullptr ? impl_->mapped : nullptr; }
uint8_t* ZhaCache::scratch_device() { return impl_ != nullptr ? impl_->stage : nullptr; }
const uint8_t* ZhaCache::scratch_device() const { return impl_ != nullptr ? impl_->stage : nullptr; }
const ZhaLayer* ZhaCache::slot_layer(int slot) const {
    if (impl_ == nullptr || slot < 0 || static_cast<size_t>(slot) >= impl_->layers.size()) return nullptr;
    return &impl_->layers[static_cast<size_t>(slot)];
}

namespace {

Result ops_caps(int device_index, ZhaCaps* out) {
    if (out == nullptr) return error("ZHA caps: null output pointer");
    int dev = device_index;
    if (dev < 0) {
        Result r = check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
        if (!r.ok()) return r;
    }
    int can_map = 0, uva = 0;
    Result r = check_cuda(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev),
                          "cudaDeviceGetAttribute(CanMapHostMemory)");
    if (!r.ok()) return r;
    r = check_cuda(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, dev),
                   "cudaDeviceGetAttribute(UnifiedAddressing)");
    if (!r.ok()) return r;
    ZhaCaps caps = base_caps();
    if (can_map && uva) {
        caps.flags |= zha_cap_bit(ZhaCap::MappedHostSupported) | zha_cap_bit(ZhaCap::Available);
    }
    *out = caps;
    return {};
}

Result ops_init(ZhaCache* cache, const ZhaConfig& cfg) {
    if (cache == nullptr) return error("ZHA init: null cache pointer");
    return cache->init(cfg);
}

Result ops_bind(ZhaCache* cache, int slot, void* ks, void* vs, int summary_step_bytes, ZhaLayer* out_layer) {
    if (cache == nullptr) return error("ZHA bind: null cache pointer");
    if (out_layer == nullptr) return error("ZHA bind: null output layer pointer");
    return cache->bind(slot, ks, vs, summary_step_bytes, *out_layer);
}

Result ops_rebuild(const ZhaCache* cache, int64_t positions, void* stream) {
    if (cache == nullptr) return error("ZHA rebuild: null cache pointer");
    return cache->rebuild(positions, stream);
}

Result ops_attend(const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream) {
    // Direct extension call: geometry/pointer validation is identical; ownership was established by bind().
    return launch_attend(layer, query, rows, stream);
}

Result ops_release(ZhaCache* cache) {
    if (cache == nullptr) return error("ZHA release: null cache pointer");
    return cache->release();
}

}  // namespace

const ZhaOps* ops() {
    static const ZhaOps kOps{kExtensionVersion, &ops_caps, &ops_init, &ops_bind, &ops_rebuild, &ops_attend,
                             &ops_release};
    return &kOps;
}

}  // namespace basalt::backend::zha
