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

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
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
    // Consume the sticky CUDA runtime error so a later kernel-launch check does not report this stale error.
    const cudaError_t cleared = cudaGetLastError();
    (void)cleared;
    return error(std::string("ZHA ") + what + ": " + cudaGetErrorString(e));
}

Result launch_attend_kernels(const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream) {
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

Result probe_mapped_host(int device, int& can_map, int& uva) {
    can_map = 0;
    uva = 0;
    Result r = check_cuda(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device),
                          "cudaDeviceGetAttribute(CanMapHostMemory)");
    if (!r.ok()) return r;
    r = check_cuda(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, device),
                   "cudaDeviceGetAttribute(UnifiedAddressing)");
    return r;
}

Result probe_runtime_caps(int device, ZhaCaps& caps) {
    caps = base_caps();
    int can_map = 0, uva = 0;
    Result r = probe_mapped_host(device, can_map, uva);
    if (!r.ok()) return r;
    if (can_map && uva) {
        caps.flags |= zha_cap_bit(ZhaCap::MappedHostSupported) | zha_cap_bit(ZhaCap::Available) |
                      zha_cap_bit(ZhaCap::Portable);
    }
    return {};
}

struct OwnerState {
    std::mutex mutex;
    uint64_t generation = 0;
    int device = -1;
    bool active = false;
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
    bool stream_set = false;
    void* stream = nullptr;
    ZhaCaps caps{};
};

std::mutex g_owner_registry_mutex;
std::unordered_map<uint64_t, std::shared_ptr<OwnerState>> g_owner_registry;
std::atomic<uint64_t> g_next_generation{1};

uint64_t allocate_generation() {
    uint64_t g = g_next_generation.fetch_add(1, std::memory_order_relaxed);
    if (g == 0) g = g_next_generation.fetch_add(1, std::memory_order_relaxed);
    return g;
}

bool register_owner(const std::shared_ptr<OwnerState>& owner) {
    std::lock_guard<std::mutex> lock(g_owner_registry_mutex);
    try {
        g_owner_registry.emplace(owner->generation, owner);
    } catch (...) {
        return false;
    }
    return true;
}

void unregister_owner(uint64_t generation) {
    if (generation == 0) return;
    std::lock_guard<std::mutex> lock(g_owner_registry_mutex);
    g_owner_registry.erase(generation);
}

std::shared_ptr<OwnerState> lookup_owner(uint64_t generation) {
    if (generation == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_owner_registry_mutex);
    const auto it = g_owner_registry.find(generation);
    return it == g_owner_registry.end() ? nullptr : it->second;
}

Result check_current_device(const OwnerState& owner, const char* what) {
    int current = -1;
    Result r = check_cuda(cudaGetDevice(&current), "cudaGetDevice");
    if (!r.ok()) return r;
    if (current != owner.device) {
        return error(std::string("ZHA ") + what + ": active CUDA device " + std::to_string(current) +
                     " differs from cache allocation device " + std::to_string(owner.device) +
                     " (ZHA is single-GPU; switch back or use a cache per device)");
    }
    return {};
}

Result check_stream_locked(const OwnerState& owner, void* stream, const char* what) {
    if (owner.stream_set && owner.stream != stream) {
        return error(std::string("ZHA ") + what +
                     ": single-stream restriction violated (shared staging buffer is owned by the first stream used "
                     "by this cache; use one stream per cache/session)");
    }
    return {};
}

void commit_stream_locked(OwnerState& owner, void* stream) {
    if (!owner.stream_set) {
        owner.stream_set = true;
        owner.stream = stream;
    }
}

bool same_layer(const ZhaLayer& a, const ZhaLayer& b) {
    return a.owner_generation == b.owner_generation && a.k == b.k && a.v == b.v && a.ks == b.ks &&
           a.vs == b.vs && a.stage == b.stage && a.tail == b.tail && a.tags == b.tags && a.row == b.row &&
           a.stride == b.stride && a.summary_stride == b.summary_stride && a.heads == b.heads && a.ink == b.ink;
}

Result validate_layer_owner_locked(const OwnerState& owner, const ZhaLayer& layer, const char* what) {
    if (layer.owner_generation == 0 || layer.owner_generation != owner.generation) {
        return error(std::string("ZHA ") + what +
                     ": layer is not bound to this cache (unowned/stale/foreign generation)");
    }
    for (const ZhaLayer& bound : owner.layers) {
        if (bound.k != nullptr && same_layer(bound, layer)) return {};
    }
    return error(std::string("ZHA ") + what +
                 ": layer does not match any bound layer of this cache (stale or modified layer fields)");
}

Result read_and_validate_positions(const OwnerState& owner, const ZhaQuery& query, int rows, void* stream) {
    std::array<int32_t, kMaxRows> host_positions;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t e;
    if (stream == nullptr) {
        e = cudaMemcpy(host_positions.data(), query.pos, static_cast<size_t>(rows) * sizeof(int32_t),
                       cudaMemcpyDeviceToHost);
    } else {
        e = cudaMemcpyAsync(host_positions.data(), query.pos, static_cast<size_t>(rows) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st);
        if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    }
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return error(std::string("ZHA attend position readback failed: ") + cudaGetErrorString(e));
    }
    return validate_positions(host_positions.data(), rows, owner.context);
}

Result attend_locked(OwnerState& owner, const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream,
                     const char* what) {
    Result v = validate_query(layer, query, rows);
    if (!v.ok()) return v;
    v = validate_layer_owner_locked(owner, layer, what);
    if (!v.ok()) return v;
    v = check_current_device(owner, what);
    if (!v.ok()) return v;
    v = check_stream_locked(owner, stream, what);
    if (!v.ok()) return v;
    // Device positions are read back (synchronizing the caller stream) and bounds/contiguity validated before any
    // kernel launch; this prevents out-of-range staged/refined leaf and summary accesses.
    v = read_and_validate_positions(owner, query, rows, stream);
    if (!v.ok()) return v;
    commit_stream_locked(owner, stream);
    return launch_attend_kernels(layer, query, rows, stream);
}

}  // namespace

struct ZhaCache::Impl {
    std::shared_ptr<OwnerState> owner;
};

ZhaCache::ZhaCache() noexcept = default;
ZhaCache::~ZhaCache() {
    (void)release();
    delete impl_;
    impl_ = nullptr;
}

Result ZhaCache::init(const ZhaConfig& cfg) {
    if (impl_ != nullptr) {
        bool active = false;
        if (impl_->owner) {
            std::lock_guard<std::mutex> lock(impl_->owner->mutex);
            active = impl_->owner->active;
        }
        if (active) return error("ZHA cache already initialized (call release() first)");
        // Release() keeps the Impl shell so concurrent ops can safely observe active=false; re-init discards it.
        delete impl_;
        impl_ = nullptr;
    }
    Result v = validate_config(cfg);
    if (!v.ok()) return v;

    int device = 0;
    Result r = check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    if (!r.ok()) return r;
    int can_map = 0, uva = 0;
    r = probe_mapped_host(device, can_map, uva);
    if (!r.ok()) return r;
    if (!can_map || !uva) {
        return refused("ZHA requires mapped pinned host memory and unified addressing (device " +
                       std::to_string(device) + " lacks cudaDevAttrCanMapHostMemory/UnifiedAddressing)");
    }

    const uint64_t bytes = zha::leaf_bytes(cfg.ink, cfg.heads, cfg.layers, cfg.context);
    const uint64_t scratch = zha::scratch_bytes(cfg.ink, cfg.heads, cfg.layers);
    std::shared_ptr<OwnerState> owner;
    try {
        owner = std::make_shared<OwnerState>();
    } catch (...) {
        return error("ZHA cache allocation failed");
    }
    owner->device = device;
    owner->leaf_bytes = bytes;
    owner->scratch_bytes = scratch;
    owner->heads = cfg.heads;
    owner->count = cfg.layers;
    owner->context = cfg.context;
    owner->ink = cfg.ink;
    owner->caps = base_caps();
    owner->caps.flags |= zha_cap_bit(ZhaCap::MappedHostSupported) | zha_cap_bit(ZhaCap::Available) |
                         zha_cap_bit(ZhaCap::Portable);

    auto cleanup = [&]() {
        owner->active = false;
        if (owner->stage != nullptr) {
            cudaFree(owner->stage);
            owner->stage = nullptr;
        }
        if (owner->host != nullptr) {
            cudaFreeHost(owner->host);
            owner->host = nullptr;
        }
        owner->mapped = nullptr;
    };
    r = check_cuda(cudaHostAlloc(&owner->host, static_cast<size_t>(bytes), cudaHostAllocMapped), "cudaHostAlloc");
    if (!r.ok()) {
        r.message += " (" + std::to_string(bytes >> 20) + " MiB mapped pinned leaves)";
        cleanup();
        return r;
    }
    cudaError_t e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&owner->mapped), owner->host, 0);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        cleanup();
        return error(std::string("ZHA cudaHostGetDevicePointer: ") + cudaGetErrorString(e));
    }
    e = cudaMalloc(reinterpret_cast<void**>(&owner->stage), static_cast<size_t>(scratch));
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        cleanup();
        return error(std::string("ZHA cudaMalloc staging scratch (") + std::to_string(scratch) + " bytes): " +
                     cudaGetErrorString(e));
    }
    e = cudaMemset(owner->stage, 0xff, static_cast<size_t>(scratch));
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        cleanup();
        return error(std::string("ZHA cudaMemset staging scratch: ") + cudaGetErrorString(e));
    }
    // Allocation/memset are plan-time; sync so tags are initialized before a non-blocking caller stream.
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        cleanup();
        return error(std::string("ZHA staging init sync: ") + cudaGetErrorString(e));
    }
    try {
        owner->layers.resize(static_cast<size_t>(cfg.slots));
    } catch (...) {
        cleanup();
        return error("ZHA slot table allocation failed");
    }
    owner->generation = allocate_generation();
    owner->active = true;
    if (!register_owner(owner)) {
        cleanup();
        return error("ZHA cache generation registry allocation failed");
    }
    Impl* impl = new (std::nothrow) Impl;
    if (!impl) {
        owner->active = false;
        unregister_owner(owner->generation);
        cleanup();
        return error("ZHA cache allocation failed");
    }
    impl->owner = owner;
    impl_ = impl;
    return {};
}

Result ZhaCache::release() {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return {};
    const std::shared_ptr<OwnerState> owner = impl->owner;
    Result result;
    {
        std::lock_guard<std::mutex> lock(owner->mutex);
        if (!owner->active) return {};
        int current = -1;
        Result r = check_cuda(cudaGetDevice(&current), "release cudaGetDevice");
        if (!r.ok()) return r;
        const bool switched = current != owner->device;
        if (switched) {
            r = check_cuda(cudaSetDevice(owner->device), "release cudaSetDevice");
            if (!r.ok()) return r;
        }
        const cudaError_t sync = cudaDeviceSynchronize();
        if (sync != cudaSuccess) {
            if (switched) (void)cudaSetDevice(current);
            return error(std::string("ZHA release: cudaDeviceSynchronize before free failed: ") +
                         cudaGetErrorString(sync));
        }
        cudaError_t free_stage = cudaSuccess, free_host = cudaSuccess;
        if (owner->stage != nullptr) free_stage = cudaFree(owner->stage);
        if (owner->host != nullptr) free_host = cudaFreeHost(owner->host);
        owner->stage = nullptr;
        owner->host = nullptr;
        owner->mapped = nullptr;
        owner->active = false;
        if (switched) {
            const cudaError_t restore = cudaSetDevice(current);
            if (restore != cudaSuccess) {
                result = error(std::string("ZHA release: restore CUDA device failed: ") + cudaGetErrorString(restore));
            }
        }
        if (free_stage != cudaSuccess) {
            result = error(std::string("ZHA cudaFree staging scratch: ") + cudaGetErrorString(free_stage));
        }
        if (free_host != cudaSuccess) {
            result = error(std::string("ZHA cudaFreeHost leaves: ") + cudaGetErrorString(free_host));
        }
    }
    unregister_owner(owner->generation);
    return result;
}

Result ZhaCache::bind(int slot, void* ks, void* vs, int summary_step_bytes, ZhaLayer& out_layer) {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return error("ZHA cache is not initialized");
    const std::shared_ptr<OwnerState> owner = impl->owner;
    std::lock_guard<std::mutex> lock(owner->mutex);
    if (!owner->active) return error("ZHA cache has been released");
    Result v = check_current_device(*owner, "bind");
    if (!v.ok()) return v;
    if (slot < 0 || static_cast<size_t>(slot) >= owner->layers.size()) {
        return error("ZHA bind: slot " + std::to_string(slot) + " out of range 0.." +
                     std::to_string(owner->layers.size() ? owner->layers.size() - 1 : 0));
    }
    v = validate_bind(owner->heads, ks, vs, summary_step_bytes);
    if (!v.ok()) return v;
    ZhaLayer& a = owner->layers[static_cast<size_t>(slot)];
    if (a.k != nullptr) return error("ZHA bind: duplicate ZHA slot " + std::to_string(slot));
    if (owner->next >= owner->count) {
        return error("ZHA bind: all " + std::to_string(owner->count) + " configured layers are already bound");
    }
    const int index = owner->next++;
    const LeafLayout layout = leaf_layout(owner->ink, owner->heads, owner->count, owner->context, index);
    a = ZhaLayer{};
    a.k = owner->mapped + layout.k_offset;
    a.v = owner->mapped + layout.v_offset;
    a.stride = layout.stride;
    a.row = layout.row;
    a.ks = static_cast<uint8_t*>(ks);
    a.vs = static_cast<uint8_t*>(vs);
    a.summary_stride = summary_step_bytes * kChunk;
    a.heads = owner->heads;
    a.ink = owner->ink;
    a.stage = owner->stage;
    // Per-layer tail block follows the shared staging buffer: scratch_bytes(layers=index) is the start of this
    // layer's ring/tag block (layers=0 is the shared staging size).
    a.tail = owner->stage + zha::scratch_bytes(owner->ink, owner->heads, index);
    a.tags = reinterpret_cast<int32_t*>(a.tail + 2 * kRing * a.row);
    a.owner_generation = owner->generation;
    out_layer = a;
    return {};
}

Result ZhaCache::rebuild(int64_t positions, void* stream) const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return error("ZHA cache is not initialized");
    const std::shared_ptr<OwnerState> owner = impl->owner;
    std::lock_guard<std::mutex> lock(owner->mutex);
    if (!owner->active) return error("ZHA cache has been released");
    Result v = check_current_device(*owner, "rebuild");
    if (!v.ok()) return v;
    v = validate_rebuild(positions, owner->context);
    if (!v.ok()) return v;
    v = check_stream_locked(*owner, stream, "rebuild");
    if (!v.ok()) return v;
    commit_stream_locked(*owner, stream);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    for (const ZhaLayer& a : owner->layers) {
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
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return error("ZHA cache is not initialized");
    const std::shared_ptr<OwnerState> owner = impl->owner;
    std::lock_guard<std::mutex> lock(owner->mutex);
    if (!owner->active) return error("ZHA cache has been released");
    return attend_locked(*owner, layer, query, rows, stream, "attend");
}

bool ZhaCache::initialized() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return false;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active;
}
bool ZhaCache::ink() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return false;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active && impl->owner->ink;
}
int ZhaCache::heads() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->heads : 0;
}
int ZhaCache::layers() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->count : 0;
}
int ZhaCache::slots() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? static_cast<int>(impl->owner->layers.size()) : 0;
}
int ZhaCache::bound() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->next : 0;
}
int64_t ZhaCache::context() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->context : 0;
}
uint64_t ZhaCache::leaf_bytes() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->leaf_bytes : 0;
}
uint64_t ZhaCache::scratch_bytes() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return 0;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->scratch_bytes : 0;
}
ZhaCaps ZhaCache::capabilities() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return base_caps();
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->caps : base_caps();
}
uint8_t* ZhaCache::leaf_host() {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? static_cast<uint8_t*>(impl->owner->host) : nullptr;
}
const uint8_t* ZhaCache::leaf_host() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? static_cast<const uint8_t*>(impl->owner->host) : nullptr;
}
uint8_t* ZhaCache::leaf_device() {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->mapped : nullptr;
}
const uint8_t* ZhaCache::leaf_device() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->mapped : nullptr;
}
uint8_t* ZhaCache::scratch_device() {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->stage : nullptr;
}
const uint8_t* ZhaCache::scratch_device() const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    return impl->owner->active ? impl->owner->stage : nullptr;
}
const ZhaLayer* ZhaCache::slot_layer(int slot) const {
    Impl* impl = impl_;
    if (impl == nullptr || !impl->owner) return nullptr;
    std::lock_guard<std::mutex> lock(impl->owner->mutex);
    if (!impl->owner->active || slot < 0 || static_cast<size_t>(slot) >= impl->owner->layers.size()) return nullptr;
    return &impl->owner->layers[static_cast<size_t>(slot)];
}

namespace {

Result ops_caps(int device_index, ZhaCaps* out) {
    if (out == nullptr) return error("ZHA caps: null output pointer");
    int dev = device_index;
    if (dev < 0) {
        Result r = check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
        if (!r.ok()) return r;
    }
    ZhaCaps caps;
    Result r = probe_runtime_caps(dev, caps);
    if (!r.ok()) return r;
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
    const std::shared_ptr<OwnerState> owner = lookup_owner(layer.owner_generation);
    if (!owner) {
        return error("ZHA ops.attend: layer is not bound to an active ZHA cache (released, stale or foreign generation)");
    }
    std::lock_guard<std::mutex> lock(owner->mutex);
    if (!owner->active) return error("ZHA ops.attend: ZHA cache has been released");
    return attend_locked(*owner, layer, query, rows, stream, "ops.attend");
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
