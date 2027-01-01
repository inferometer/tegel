// include/basalt/core/expert_uploads.hpp - copies experts into a tier's places beside the token path.
//
// A thread queues each blob's copy on a stream of its own, a pageable one through page-locked memory, so the caller never
// waits for the bus. A place holds its expert only once the copy has landed; until then its expert runs
// where it did before.
#pragma once

#include "basalt/core/expert_form.hpp"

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

/// The expert a copy replaces: page-locked memory it goes to first, there once the copy has landed (null: it goes nowhere).
struct LeavingExpert {
    uint8_t* keep = nullptr;
    ExpertSize size;
};

class ExpertUploads {
public:
    ExpertUploads() = default;
    ~ExpertUploads() { close(); }
    ExpertUploads(const ExpertUploads&) = delete;
    ExpertUploads& operator=(const ExpertUploads&) = delete;

    /// `depth` copies of at most `blob_bytes` under way at once, into a tier of `places` on `device`. `scratch_bytes`: the
    /// most an expert's form needs on the card.
    bool open(int device, size_t blob_bytes, int depth, int64_t places, std::string& err, size_t scratch_bytes = 0);
    void close();

    /// The copies that can start now.
    int room() const { return static_cast<int>(free_.size()); }
    int under_way() const { return static_cast<int>(started_.size()); }
    /// Starts a copy into `place` at `dst`, which no device work reads any more. Needs room(). Copies land in the order
    /// they started, so a place taken again before its copy landed ends up with the later expert.  The size's zeros are
    /// written behind the blob, where a larger expert may have been.  The place gets the blob as it lies; `locked`: that is in
    /// page-locked memory, which keeps it until the copy has landed, so the bus reads it there and the CPU copies nothing.
    /// `leaving_ram_form`: the leaving expert lies in its size's form. `turn`: so does the blob, and the place gets the file's,
    /// turned on the card behind the copy.
    void start(int32_t place, uint8_t* dst, const uint8_t* blob, const ExpertSize& size, const LeavingExpert& leaving = {}, bool leaving_ram_form = false, bool locked = false,
               bool turn = false);
    /// Whether `place` holds what was last started into it.
    bool holds(int32_t place) const { return waiting_.empty() || waiting_[static_cast<size_t>(place)] == 0; }
    /// Takes note of the copies that have landed; `wait`: of all of them. False with `err` when a copy failed.
    bool collect(bool wait, std::string& err);

private:
    struct Copy {
        int event = 0;
        int32_t place = 0;
        uint8_t* dst = nullptr;
        const uint8_t* blob = nullptr;
        ExpertSize size;
        bool leaving_ram_form = false;
        bool locked = false, turn = false;
        LeavingExpert leaving;
    };
    void run();

    int device_ = 0;
    size_t blob_ = 0;
    static constexpr int kStaged = 2;     // one is filled while the bus reads the other
    uint8_t* staging_ = nullptr;          // kStaged blobs, for those that are not page-locked
    cudaEvent_t staged_[kStaged] = {};    // the last copy out of each
    uint8_t* scratch_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::vector<cudaEvent_t> done_;       // of the copies
    std::vector<int> free_;               // of done_, the caller's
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
