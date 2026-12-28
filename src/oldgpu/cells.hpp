// src/oldgpu/cells.hpp - how a runtime gives out its attention caches so that a chat can be parked
// (model::Conversation::cells and copy_cells): for caches with one row a position.
#pragma once

#include "basalt/core/on_device.hpp"
#include "model/conversation_session.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <tuple>

namespace basalt::oldgpu {

/// A layer's cells below `positions`: where each of its caches starts on `device`, and the bytes of a row. `format`: how the
/// runtime writes a row, 0 for its FP16, 1 for INT8, 2 for FP8; a chat stored in another one is read again, not taken for this one.
struct CacheRows {
    void* at = nullptr;
    size_t row_bytes = 0;
};
template <size_t N>
model::ConversationCells cells_of(int device, int64_t positions, int64_t heads, int64_t head_dim, const CacheRows (&caches)[N], int format = 0) {
    model::ConversationCells c;
    static_assert(N <= std::tuple_size_v<decltype(c.parts)>, "a layer's cells have no more parts");
    c.device = device;
    c.shape.format = format, c.shape.cells = positions, c.shape.page_size = 1, c.shape.heads = heads, c.shape.head_dim = head_dim;
    size_t i = 0;
    for (const CacheRows& r : caches) c.parts[i++] = {static_cast<uint8_t*>(r.at), static_cast<size_t>(positions) * r.row_bytes};
    return c;
}

/// Copies between host memory and a cache behind the work on `stream`, which is `device`'s, and waits for it.
inline bool copy_cells(int device, cudaStream_t stream, void* to, const void* from, size_t bytes, bool to_host) {
    const core::OnDevice on(device);
    return cudaMemcpyAsync(to, from, bytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaStreamSynchronize(stream) == cudaSuccess;
}

}  // namespace basalt::oldgpu
