// src/models/qwen4exp/oldgpu_expert_flights.hpp - experts on their way to the card while it decodes: those the running layer
// misses and those the next one is likely to.  One stream carries them in the order they were sent.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {

class ExpertFlights {
public:
    static constexpr int kMost = 48;   ///< under way at once, two layers' together

    struct Flight {
        int64_t layer;
        int32_t expert;
        const uint8_t* blob;    ///< where it lands
        int event;
        std::chrono::steady_clock::time_point due;   ///< when it lands at the link's usual speed
    };

    /// `stream` carries the copies; `link_us`: what one of each layer's experts takes.
    cudaError_t open(cudaStream_t stream, std::vector<double> link_us) {
        stream_ = stream;
        link_us_ = std::move(link_us);
        landed_.assign(kMost, nullptr);
        cudaError_t e = cudaSuccess;
        for (cudaEvent_t& l : landed_)
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&l, cudaEventDisableTiming);
        return e;
    }
    /// Before the experts' memory goes.
    void close() {
        if (stream_ != nullptr) (void) settle();
        stream_ = nullptr;
        for (cudaEvent_t l : landed_)
            if (l != nullptr) (void) cudaEventDestroy(l);
        landed_.clear();
        flights_.clear();
    }

    /// The event slot the next send takes, which also names a free place of a buffer of kMost.
    int next() const { return static_cast<int>(sends_ % kMost); }
    /// `zeros` bytes are cleared behind the expert.  `to` has no reader left on the card.  `others_us`: what the link has to do
    /// for others first.
    cudaError_t send(int64_t layer, int32_t expert, uint8_t* to, const uint8_t* from, size_t bytes, size_t zeros, double others_us = 0.0) {
        cudaError_t e = cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream_);
        if (e == cudaSuccess && zeros > 0) e = cudaMemsetAsync(to + bytes, 0, zeros, stream_);
        if (e == cudaSuccess) e = cudaEventRecord(landed_[static_cast<size_t>(next())], stream_);
        const auto after = [](double us) { return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::micro>(us)); };
        free_at_ = std::max(free_at_, Clock::now() + after(others_us)) + after(link_us_[static_cast<size_t>(layer)]);
        flights_.push_back({layer, expert, to, next(), free_at_});
        ++sends_;
        return e;
    }

    const Flight* find(int64_t layer, int32_t expert) const {
        for (const Flight& f : flights_)
            if (f.layer == layer && f.expert == expert) return &f;
        return nullptr;
    }
    int sent_for(int64_t layer) const {
        return static_cast<int>(std::count_if(flights_.begin(), flights_.end(), [&](const Flight& f) { return f.layer == layer; }));
    }
    bool landed(const Flight& f) const { return cudaEventQuery(landed_[static_cast<size_t>(f.event)]) == cudaSuccess; }
    double rest_us(const Flight& f) const { return landed(f) ? 0.0 : until(f.due); }
    /// `reader`'s later work waits until it has landed.
    cudaError_t before(cudaStream_t reader, const Flight& f) const { return cudaStreamWaitEvent(reader, landed_[static_cast<size_t>(f.event)], 0); }
    /// The CPU computes it after all.  Its copy still ends in its place, which nobody reads.
    void drop(int64_t layer, int32_t expert) {
        std::erase_if(flights_, [&](const Flight& f) { return f.layer == layer && f.expert == expert; });
    }
    /// Layers up to this one are done with theirs.
    void forget(int64_t layer) {
        std::erase_if(flights_, [&](const Flight& f) { return f.layer <= layer; });
    }
    /// Every copy has landed when it returns.
    cudaError_t settle() {
        flights_.clear();
        return std::exchange(settled_, sends_) != sends_ ? cudaStreamSynchronize(stream_) : cudaSuccess;
    }

    /// How long the link still has to do, by its usual speed.
    double busy_us() const { return until(free_at_); }

private:
    using Clock = std::chrono::steady_clock;
    static double until(Clock::time_point t) { return std::max(0.0, std::chrono::duration<double, std::micro>(t - Clock::now()).count()); }
    cudaStream_t stream_ = nullptr;
    std::vector<double> link_us_;
    std::vector<cudaEvent_t> landed_;
    std::vector<Flight> flights_;
    uint64_t sends_ = 0, settled_ = 0;
    Clock::time_point free_at_{};
};

}  // namespace basalt::models::qwen4exp::oldgpu
