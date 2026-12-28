// src/oldgpu/cell_copies.hpp - a conversation's cells between the cards and RAM (model::Conversation::move_cells), at the
// links' speed. The driver's own copy to ordinary memory runs on one thread, which also takes the page faults of fresh
// memory; here a few threads a card share both, each with page-locked pieces of its own, and all cards copy at once.
#pragma once

#include "model/conversation_session.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace basalt::oldgpu {

class CellCopies {
public:
    static constexpr size_t kPieceBytes = size_t(4) << 20;
    static constexpr int kWorkers = 4;       ///< the most threads a card's copies take

    CellCopies() = default;
    ~CellCopies();
    CellCopies(const CellCopies&) = delete;
    CellCopies& operator=(const CellCopies&) = delete;

    /// Copies every piece after the work queued on its card; all have landed when it returns. One call at a time.
    bool run(std::span<const model::CellPiece> pieces, bool to_host);

private:
    /// A card's page-locked pieces, two a worker, kept from its first copy on. Without them the driver copies directly.
    struct Lane {
        int device = -1;
        cudaStream_t stream = nullptr;
        uint8_t* locked = nullptr;
        cudaEvent_t landed[2 * kWorkers] = {};
        std::vector<model::CellPiece> work;
        std::atomic<size_t> next{0};
    };
    Lane* lane(int device);
    static bool copy(Lane& l, int worker, bool to_host);

    std::vector<std::unique_ptr<Lane>> lanes_;
};

}  // namespace basalt::oldgpu
