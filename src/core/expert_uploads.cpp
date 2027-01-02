// src/core/expert_uploads.cpp - see expert_uploads.hpp.
#include "basalt/core/expert_uploads.hpp"

#include <cstring>
#include <utility>

namespace basalt::core {

bool ExpertUploads::open(int device, size_t blob_bytes, int depth, int64_t places, std::string& err, size_t scratch_bytes) {
    close();
    device_ = device;
    blob_ = (blob_bytes + 255) / 256 * 256;
    void* p = nullptr;
    cudaError_t e = cudaMallocHost(&p, blob_ * kStaged);
    staging_ = static_cast<uint8_t*>(p);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (e == cudaSuccess && scratch_bytes > 0) e = cudaMalloc(reinterpret_cast<void**>(&scratch_), scratch_bytes);
    done_.assign(static_cast<size_t>(depth), nullptr);
    for (cudaEvent_t& d : done_)
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d, cudaEventDisableTiming);
    for (cudaEvent_t& d : staged_)
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        err = std::string("expert uploads: ") + cudaGetErrorString(e);
        close();
        return false;
    }
    for (int i = 0; i < depth; ++i) free_.push_back(i);
    waiting_.assign(static_cast<size_t>(places), 0);
    worker_ = std::thread([this] { run(); });
    return true;
}

void ExpertUploads::close() {
    if (worker_.joinable()) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_one();
        worker_.join();
    }
    if (stream_ != nullptr) {
        (void) cudaStreamSynchronize(stream_);
        (void) cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    for (cudaEvent_t d : done_)
        if (d != nullptr) (void) cudaEventDestroy(d);
    for (cudaEvent_t& d : staged_)
        if (d != nullptr) (void) cudaEventDestroy(std::exchange(d, nullptr));
    if (staging_ != nullptr) (void) cudaFreeHost(staging_);
    if (scratch_ != nullptr) (void) cudaFree(scratch_);
    staging_ = scratch_ = nullptr;
    done_.clear();
    free_.clear();
    waiting_.clear();
    started_.clear();
    todo_.clear();
    queued_ = collected_ = 0;
    failed_ = cudaSuccess;
    stop_ = false;
}

void ExpertUploads::start(int32_t place, uint8_t* dst, const uint8_t* blob, const ExpertSize& size, const LeavingExpert& leaving, bool leaving_ram_form, bool locked,
                          bool turn) {
    const Copy c{free_.back(), place, dst, blob, size, leaving_ram_form, locked, turn, leaving};
    free_.pop_back();
    ++waiting_[static_cast<size_t>(place)];
    started_.push_back(c);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        todo_.push_back(c);
    }
    wake_.notify_one();
}

bool ExpertUploads::collect(bool wait, std::string& err) {
    while (!started_.empty()) {
        const Copy c = started_.front();
        cudaError_t e = cudaSuccess;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (wait) moved_.wait(lock, [&] { return queued_ > collected_ || failed_ != cudaSuccess; });
            e = failed_;
            if (e == cudaSuccess && queued_ == collected_) return true;
        }
        cudaEvent_t done = done_[static_cast<size_t>(c.event)];
        if (e == cudaSuccess) e = wait ? cudaEventSynchronize(done) : cudaEventQuery(done);
        if (e == cudaErrorNotReady) return true;
        if (e != cudaSuccess) {
            err = std::string("expert upload: ") + cudaGetErrorString(e);
            return false;
        }
        started_.pop_front();
        ++collected_;
        --waiting_[static_cast<size_t>(c.place)];
        free_.push_back(c.event);
    }
    return true;
}

void ExpertUploads::run() {
    cudaError_t e = cudaSetDevice(device_);
    int next = 0;   // of the staged blobs
    for (;;) {
        Copy c;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (e != cudaSuccess) failed_ = e;
            wake_.wait(lock, [&] { return stop_ || !todo_.empty(); });
            if (stop_) return;
            c = todo_.front();
            todo_.pop_front();
        }
        if (const LeavingExpert& l = c.leaving; e == cudaSuccess && l.keep != nullptr)
            e = l.size.to_ram(stream_, c.dst, c.leaving_ram_form, l.keep, scratch_);
        const ExpertSize& size = c.size;
        const uint8_t* from = c.blob;
        cudaEvent_t read = nullptr;
        if (!c.locked) {
            uint8_t* staged = staging_ + static_cast<size_t>(next) * blob_;
            read = staged_[next];
            next = (next + 1) % kStaged;
            if (e == cudaSuccess) e = cudaEventSynchronize(read);
            if (e == cudaSuccess) std::memcpy(staged, c.blob, size.bytes);
            from = staged;
        }
        if (e == cudaSuccess) e = cudaMemcpyAsync(c.dst, from, size.bytes, cudaMemcpyHostToDevice, stream_);
        if (e == cudaSuccess && read != nullptr) e = cudaEventRecord(read, stream_);
        if (e == cudaSuccess && c.turn) e = size.form->turn(stream_, c.dst, size.bytes, 1, false, scratch_);
        if (e == cudaSuccess && size.zeros > 0) e = cudaMemsetAsync(c.dst + size.bytes, 0, size.zeros, stream_);
        if (e == cudaSuccess) e = cudaEventRecord(done_[static_cast<size_t>(c.event)], stream_);
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (e != cudaSuccess) failed_ = e;
            ++queued_;
        }
        moved_.notify_one();
    }
}

}  // namespace basalt::core
