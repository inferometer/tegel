// src/oldgpu/chunk_buffers.hpp - lays a chunk's buffers one behind the other, in a stage's own memory or in places the
// experts lend.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

/// From `at` on; from null it only counts.
class ChunkBuffers {
public:
    explicit ChunkBuffers(uint8_t* at) : at_(reinterpret_cast<uintptr_t>(at)) {}
    template <class T>
    void operator()(T*& p, size_t count) {
        p = reinterpret_cast<T*>(at_ + bytes_);
        bytes_ += (count * sizeof(T) + 255) / 256 * 256;
    }
    uint64_t bytes() const { return bytes_; }

private:
    uintptr_t at_;
    uint64_t bytes_ = 0;
};

}  // namespace basalt::oldgpu
