// src/oldgpu/lent_cells.hpp - a model that lies wholly on its card lends the end of its attention caches: the encoder of
// a picture (pictures.hpp) works there, and what the conversation holds in that part waits in host memory meanwhile.
//
// A dense model has no expert tier whose places could give way, and its weights fill the card. Its caches are sized for
// the whole context, so their end is the one large region that a conversation rarely fills; the cells it does hold there
// are copied out and back, at most as many bytes as were lent. The idea of borrowing spare cache room for the encoder
// is Basalt's (ModelSession::images_begin).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace basalt::oldgpu {

/// Bytes of device memory that hold something.
struct Held {
    uint8_t* at = nullptr;
    size_t bytes = 0;
};

/// The parts of `held` that lie in [from, end).
inline std::vector<Held> inside(std::span<const Held> held, const uint8_t* from, const uint8_t* end) {
    std::vector<Held> in;
    for (const Held& h : held) {
        uint8_t* const a = h.at < from ? const_cast<uint8_t*>(from) : h.at;
        const uint8_t* const b = h.at + h.bytes < end ? h.at + h.bytes : end;
        if (a < b) in.push_back({a, static_cast<size_t>(b - a)});
    }
    return in;
}

/// Where a region of at least `bytes` bytes that ends with [first, end) begins, on a multiple of `align` (a power of two);
/// null when [first, end) is smaller.
inline uint8_t* region_start(uint8_t* first, uint8_t* end, uint64_t bytes, uintptr_t align = 4096) {
    if (bytes == 0 || static_cast<uint64_t>(end - first) < bytes) return nullptr;
    uint8_t* const at = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(end - bytes) & ~(align - 1));
    return at < first ? nullptr : at;
}

class LentCells {
public:
    /// The end of [first, end) on the current card, at least `bytes`, for other work until give_back(); the parts of `held`
    /// there are in host memory then. Null with nothing changed: the region is too small, or RAM for those parts is short.
    uint8_t* lend(uint8_t* first, uint8_t* end, uint64_t bytes, std::span<const Held> held, cudaStream_t stream);
    /// The same from the card's free memory, when `bytes` leave `spare` of it free: nothing waits anywhere. Null otherwise.
    uint8_t* plain(uint64_t bytes, uint64_t spare);
    /// The parts are where they were. False: a copy failed, and the conversation's cells there are lost.
    bool give_back(cudaStream_t stream, std::string& err);
    bool lent() const { return lent_ || plain_ != nullptr; }
    /// Bytes that wait in host memory.
    uint64_t waiting() const { return keep_.size(); }

private:
    bool lent_ = false;
    void* plain_ = nullptr;
    std::vector<Held> parts_;
    std::vector<uint8_t> keep_;
};

}  // namespace basalt::oldgpu
