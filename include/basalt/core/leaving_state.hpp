// include/basalt/core/leaving_state.hpp - a conversation's running state on its way from a card to the host, while the model
// goes on.
//
// CheckpointDeferral's other way snapshots the state into a spare buffer on the card, as large as the state. This one needs no
// spare: the state leaves from where it lies, on a stream of its own, a few MiB at a time in the order in which the model
// lists its pieces. In return the model says what it is about to write over, and its stream waits for that part's copy and for
// no more. A model that lists the pieces in the order in which it writes them, layer by layer, hardly waits.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace basalt::core {

/// The model owns one for each card's part of its state and names it in RunningState. start() and finish() are the server's,
/// before_write() is the model's: the thread that feeds a card may call it during a finish(), and none does during a start().
class LeavingState {
public:
    static constexpr size_t kStep = size_t(4) << 20;   ///< the most bytes between two points a write can wait for
    LeavingState() = default;
    ~LeavingState();
    LeavingState(const LeavingState&) = delete;
    LeavingState& operator=(const LeavingState&) = delete;

    /// Copies the regions, which lie on the current device, into the segment's page-locked host bytes: as they are after the
    /// work queued on `stream` so far, the stream of every later write to them. False with nothing under way.
    bool start(const SaveSegment& segment, cudaStream_t stream, std::string& error);
    /// Waits until the bytes of the last start() have landed; false if the copy failed.
    bool finish(std::string& error);
    /// The work queued on the model's stream from now on may write `bytes` at `dev`: any memory of the state, any other too.
    void before_write(const void* dev, size_t bytes);
    void before_write(const std::vector<DeviceRegion>& regions) {
        for (const DeviceRegion& r : regions) before_write(r.dev, r.bytes);
    }
    /// The copies' stream. Work queued on it holds up the copies after it (the tests do that).
    cudaStream_t stream(std::string& error);

private:
    friend struct LeavingStateTest;     // tests/core/leaving_state_test.cpp
    /// A copy of its own: memory of two regions may be two allocations though it lies back to back.
    struct Part {
        const uint8_t* dev;
        size_t bytes;
        size_t event;                   ///< of landed_: small parts share the one behind the last of them
    };
    int device_ = -1;
    cudaStream_t stream_ = nullptr, model_ = nullptr;
    cudaEvent_t begin_ = nullptr;
    std::vector<cudaEvent_t> landed_;   ///< of each part; those of an earlier, longer state stay for the next
    std::vector<Part> parts_;           ///< in the order of their copies
    size_t next_ = 0;                   ///< the model's stream has waited for the parts before this one, or need not
};

}  // namespace basalt::core
