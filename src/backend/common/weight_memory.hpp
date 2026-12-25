// src/backend/common/weight_memory.hpp - device memory for weights and small buffers, carved from shared blocks.
//
// The driver rounds an allocation of its own up to its page size, which over a model's many tensors adds up to room for
// hundreds of experts. A block goes back to the driver when the last piece of it is freed.
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace basalt::backend {

class WeightMemory {
public:
    static constexpr size_t kPage = size_t{2} << 20;       // what the driver rounds to
    static constexpr size_t kBlock = size_t{32} << 20;
    static constexpr size_t kAlign = 256;
    static constexpr size_t kReadPast = 4096;              // kernels' last loads may run past a piece

    static WeightMemory& instance() {
        static WeightMemory m;
        return m;
    }

    /// `bytes` on the current device.
    cudaError_t alloc(void** out, size_t bytes) {
        *out = nullptr;
        int device = 0;
        if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
        const size_t need = piece(bytes);
        const std::lock_guard<std::mutex> lock(mu_);
        for (Block& b : blocks_)
            if (b.device == device && b.size - b.used >= need + kReadPast) {
                *out = b.take(need);
                return cudaSuccess;
            }
        const size_t least = least_block(need);
        Block b;
        b.device = device;
        b.size = std::max(least, kBlock);
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, b.size);
        if (e == cudaErrorMemoryAllocation && b.size > least) {
            b.size = least;
            e = cudaMalloc(&p, b.size);
        }
        if (e != cudaSuccess) return e;
        b.base = static_cast<uint8_t*>(p);
        *out = b.take(need);
        blocks_.push_back(b);
        return cudaSuccess;
    }

    void free(void* p) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& b) {
            return static_cast<uint8_t*>(p) >= b.base && static_cast<uint8_t*>(p) < b.base + b.size;
        });
        if (at == blocks_.end() || --at->live > 0) return;
        (void) cudaFree(at->base);
        blocks_.erase(at);
    }

    /// What the same allocations take from the driver on a device without blocks.
    class Count {
    public:
        void add(size_t bytes) {
            const size_t need = piece(bytes);
            const auto at = std::find_if(left_.begin(), left_.end(), [&](size_t left) { return left >= need + kReadPast; });
            if (at != left_.end()) return (void) (*at -= need);
            const size_t block = std::max(least_block(need), kBlock);
            total_ += block;
            left_.push_back(block - need);
        }
        uint64_t bytes() const { return total_; }

    private:
        std::vector<size_t> left_;               ///< of each block
        uint64_t total_ = 0;
    };

private:
    static size_t piece(size_t bytes) { return (std::max<size_t>(bytes, 1) + kAlign - 1) / kAlign * kAlign; }
    static size_t least_block(size_t need) { return (need + kReadPast + kPage - 1) / kPage * kPage; }
    struct Block {
        int device = 0;
        uint8_t* base = nullptr;
        size_t size = 0, used = 0;
        int live = 0;
        void* take(size_t n) {
            void* p = base + used;
            used += n;
            ++live;
            return p;
        }
    };
    std::mutex mu_;
    std::vector<Block> blocks_;
};

}  // namespace basalt::backend
