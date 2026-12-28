// src/oldgpu/lent_cells.cpp - see lent_cells.hpp.
#include "oldgpu/lent_cells.hpp"

#include <new>

namespace basalt::oldgpu {

uint8_t* LentCells::lend(uint8_t* first, uint8_t* end, uint64_t bytes, std::span<const Held> held, cudaStream_t stream) {
    if (lent()) return nullptr;
    uint8_t* const at = region_start(first, end, bytes);
    if (at == nullptr) return nullptr;
    std::vector<Held> parts = inside(held, at, end);
    size_t all = 0;
    for (const Held& h : parts) all += h.bytes;
    std::vector<uint8_t> keep;
    try {
        keep.resize(all);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
    size_t o = 0;
    for (const Held& h : parts) {
        if (cudaMemcpyAsync(keep.data() + o, h.at, h.bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) return (void) cudaGetLastError(), nullptr;
        o += h.bytes;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return (void) cudaGetLastError(), nullptr;
    parts_ = std::move(parts), keep_ = std::move(keep), lent_ = true;
    return at;
}

uint8_t* LentCells::plain(uint64_t bytes, uint64_t spare) {
    size_t free = 0, all = 0;
    if (lent() || cudaMemGetInfo(&free, &all) != cudaSuccess || free < bytes + spare) return nullptr;
    if (cudaMalloc(&plain_, bytes) != cudaSuccess) return (void) cudaGetLastError(), plain_ = nullptr, nullptr;
    return static_cast<uint8_t*>(plain_);
}

bool LentCells::give_back(cudaStream_t stream, std::string& err) {
    if (plain_ != nullptr) {
        (void) cudaStreamSynchronize(stream);
        cudaFree(plain_);
        plain_ = nullptr;
    }
    if (!lent_) return true;
    lent_ = false;
    size_t o = 0;
    bool ok = true;
    for (const Held& h : parts_) {
        ok = ok && cudaMemcpyAsync(h.at, keep_.data() + o, h.bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
        o += h.bytes;
    }
    ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;   // the bytes leave keep_ before it goes
    parts_.clear();
    std::vector<uint8_t>().swap(keep_);
    if (!ok) err = std::string("the cells lent to the picture encoder did not come back: ") + cudaGetErrorString(cudaGetLastError());
    return ok;
}

}  // namespace basalt::oldgpu
