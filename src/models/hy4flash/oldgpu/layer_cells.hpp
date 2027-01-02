// src/models/hy4flash/oldgpu/layer_cells.hpp - a sparse layer's cells as a chat is parked with them: rows of K/V, one a
// position, and the indexer's keys, one for each group of idx_pool positions. The two are cut at different places: a key is
// whole only when its group is, so a copy may keep the keys of closed groups and no part of an open one's.
#pragma once

#include "models/hy4flash/pack.hpp"
#include "oldgpu/cells.hpp"

namespace basalt::models::hy4flash::oldgpu {

/// The bytes of a key: idx_dim FP16 values.
inline size_t key_bytes(const Geometry& g) { return static_cast<size_t>(g.idx_dim) * 2; }

/// The cells below `positions`. Conversation::pooled_cells() of the same model is g.idx_pool.
inline model::ConversationCells layer_cells(const Geometry& g, int device, int64_t positions, void* kv, size_t kv_row, void* keys, bool fp8) {
    model::ConversationCells c = basalt::oldgpu::cells_of(device, positions, 1, g.kv_lora + g.rope_dim, {{kv, kv_row}}, fp8 ? 2 : 0);
    c.shape.pooled_rows = positions / g.idx_pool + 1, c.shape.idx_dim = g.idx_dim;   // with the open group's row, as the store on disk counts them
    c.parts.back() = {static_cast<uint8_t*>(keys), static_cast<size_t>(c.shape.pooled_rows) * key_bytes(g)};
    return c;
}

}  // namespace basalt::models::hy4flash::oldgpu
