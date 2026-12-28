// src/oldgpu/read_stop.hpp - a prompt nobody waits for any more ends between two layers instead of at its chunk's end.
#pragma once

#include "model/conversation_session.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <utility>

namespace basalt::oldgpu {

/// One stage's question whether the read under way is still wanted. A chunk is thousands of rows, seconds of work where experts
/// come up from RAM; shorter chunks would bring them up more often, and asking between layers changes no bit of a read that goes on.
class ReadStop {
public:
    ReadStop() = default;
    ReadStop(const ReadStop&) = delete;
    ReadStop& operator=(const ReadStop&) = delete;
    ~ReadStop() {
        for (cudaEvent_t e : layers_)
            if (e != nullptr) cudaEventDestroy(e);
    }
    /// What Conversation::stop_when was given. No chunk is under way.
    void when(std::function<bool()> stop) { stop_ = std::move(stop); }
    /// At the start of a layer of a prompt's chunk, the stage's device current: false with `err` = model::kReadStopped when the
    /// read is to end. The host stays at most two layers ahead of the card: else it would ask for all of them at once.
    bool go_on(cudaStream_t stream, std::string& err) {
        if (!stop_) return true;
        cudaEvent_t& e = layers_[layer_++ % 2];
        cudaError_t r = e == nullptr ? cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming) : cudaEventSynchronize(e);
        if (r == cudaSuccess) r = cudaEventRecord(e, stream);
        if (r != cudaSuccess) return err = std::string("a layer's end: ") + cudaGetErrorString(r), false;
        if (stop_()) return err = model::kReadStopped, false;
        return true;
    }

private:
    std::function<bool()> stop_;
    cudaEvent_t layers_[2] = {nullptr, nullptr};   ///< where the last two layers began
    unsigned layer_ = 0;
};

}  // namespace basalt::oldgpu
