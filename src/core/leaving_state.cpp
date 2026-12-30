// src/core/leaving_state.cpp - see leaving_state.hpp.
#include "basalt/core/leaving_state.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>

namespace basalt::core {
namespace {

bool fail(std::string& error, cudaError_t e) {
    (void) cudaGetLastError();   // the caller has another way: this failure must not stay the thread's last error
    error = std::string("a state's copy to the host: ") + cudaGetErrorString(e);
    return false;
}

}  // namespace

LeavingState::~LeavingState() {
    const OnDevice on(device_);
    if (stream_ != nullptr) (void) cudaStreamSynchronize(stream_);
    for (const cudaEvent_t e : landed_) cudaEventDestroy(e);
    if (begin_ != nullptr) cudaEventDestroy(begin_);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

cudaStream_t LeavingState::stream(std::string& error) {
    if (stream_ != nullptr) return stream_;
    cudaError_t e = cudaGetDevice(&device_);
    if (e == cudaSuccess && begin_ == nullptr) e = cudaEventCreateWithFlags(&begin_, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (e != cudaSuccess) stream_ = nullptr, fail(error, e);
    return stream_;
}

bool LeavingState::start(const SaveSegment& segment, cudaStream_t model, std::string& error) {
    if (!finish(error) || stream(error) == nullptr) return false;
    parts_.clear();
    next_ = 0;
    for (const DeviceRegion& r : segment.regions)
        for (size_t at = 0; at < r.bytes;) {
            const uint8_t* const dev = static_cast<const uint8_t*>(r.dev) + at;
            const bool on = !parts_.empty() && parts_.back().dev + parts_.back().bytes == dev && parts_.back().bytes < kStep;   // the host's bytes always go on
            if (!on) parts_.push_back({dev, 0});
            const size_t n = std::min(r.bytes - at, kStep - parts_.back().bytes);
            parts_.back().bytes += n;
            at += n;
        }
    cudaError_t e = cudaSuccess;
    while (e == cudaSuccess && landed_.size() < parts_.size()) {
        cudaEvent_t made = nullptr;
        if ((e = cudaEventCreateWithFlags(&made, cudaEventDisableTiming)) == cudaSuccess) landed_.push_back(made);
    }
    if (e == cudaSuccess) e = cudaEventRecord(begin_, model);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(stream_, begin_, 0);
    uint8_t* to = segment.host;
    for (size_t i = 0; e == cudaSuccess && i < parts_.size(); ++i) {
        e = cudaMemcpyAsync(to, parts_[i].dev, parts_[i].bytes, cudaMemcpyDeviceToHost, stream_);
        if (e == cudaSuccess) e = cudaEventRecord(landed_[i], stream_);
        to += parts_[i].bytes;
    }
    model_ = model;
    if (e == cudaSuccess) return true;
    (void) cudaStreamSynchronize(stream_);   // nothing writes into the host's bytes after this returns
    parts_.clear();
    return fail(error, e);
}

bool LeavingState::finish(std::string& error) {
    if (parts_.empty()) return true;
    const OnDevice on(device_);
    const cudaError_t e = cudaEventSynchronize(landed_[parts_.size() - 1]);
    return e == cudaSuccess || fail(error, e);
}

void LeavingState::before_write(const void* dev, size_t bytes) {
    if (next_ >= parts_.size() || bytes == 0) return;
    if (cudaEventQuery(landed_[parts_.size() - 1]) == cudaSuccess) {
        next_ = parts_.size();
        return;
    }
    const auto* const from = static_cast<const uint8_t*>(dev);
    for (size_t i = parts_.size(); i-- > next_;) {
        if (parts_[i].dev >= from + bytes || from >= parts_[i].dev + parts_[i].bytes) continue;
        const OnDevice on(device_);
        // the parts leave one after another, so this one's event stands for those before it
        if (cudaStreamWaitEvent(model_, landed_[i], 0) != cudaSuccess) (void) cudaEventSynchronize(landed_[i]);
        next_ = i + 1;
        return;
    }
}

}  // namespace basalt::core
