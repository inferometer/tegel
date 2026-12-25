// include/basalt/core/expert_uploads.hpp - copies experts into a tier's places beside the token path.
//
// A thread queues each blob's copy on a stream of its own, a pageable one through a pinned buffer, so the caller never
// waits for the bus. A place holds its expert only once the copy has landed; until then its expert runs
// where it did before.
#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class ExpertUploads {
public:
    ExpertUploads() = default;
    ~ExpertUploads() { close(); }
    ExpertUploads(const ExpertUploads&) = delete;
    ExpertUploads& operator=(const ExpertUploads&) = delete;

    /// `depth` copies of at most `blob_bytes` under way at once, into a tier of `places` on `device`.  `pinned`: the blobs
    /// lie in page-locked memory, so they go from there; others pass through a page-locked buffer.
    bool open(int device, size_t blob_bytes, int depth, int64_t places, std::string& err, bool pinned = false);
    void close();

    /// The copies that can start now.
    int room() const { return static_cast<int>(free_.size()); }
    int under_way() const { return static_cast<int>(started_.size()); }
    /// Starts a copy into `place` at `dst`, which no device work reads any more. Needs room(). Copies land in the order
    /// they started, so a place taken again before its copy landed ends up with the later expert.  `zeros` more bytes are
    /// cleared behind the blob, where a larger expert may have been.
    void start(int32_t place, uint8_t* dst, const uint8_t* blob, size_t bytes, size_t zeros = 0);
    /// Whether `place` holds what was last started into it.
    bool holds(int32_t place) const { return waiting_.empty() || waiting_[static_cast<size_t>(place)] == 0; }
    /// Takes note of the copies that have landed; `wait`: of all of them. False with `err` when a copy failed.
    bool collect(bool wait, std::string& err);

private:
    struct Copy {
        int buffer = 0;     // and event
        int32_t place = 0;
        uint8_t* dst = nullptr;
        const uint8_t* blob = nullptr;
        size_t bytes = 0, zeros = 0;
    };
    void run();

    int device_ = 0;
    size_t blob_ = 0;
    uint8_t* staging_ = nullptr;          // null: the blobs are page-locked themselves
    cudaStream_t stream_ = nullptr;
    std::vector<cudaEvent_t> done_;       // by buffer
    std::vector<int> free_;               // buffers, the caller's
    std::vector<int32_t> waiting_;        // copies under way, by place, the caller's
    std::deque<Copy> started_;            // the caller's, oldest first

    std::thread worker_;
    std::mutex mu_;
    std::condition_variable wake_, moved_;
    std::deque<Copy> todo_;               // under mu_
    uint64_t queued_ = 0;                 // copies handed to the stream, under mu_
    uint64_t collected_ = 0;
    cudaError_t failed_ = cudaSuccess;    // under mu_
    bool stop_ = false;
};

}  // namespace basalt::core
