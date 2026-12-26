// include/basalt/core/expert_card.hpp - one card's routed experts: the places that hold some of them, and a ring of upload
// parts that bring a prompt's others.
//
// It moves bytes and nothing else: which expert goes where, and the arithmetic on them, are its owner's. Every copy runs
// beside the owner's stream, which waits only for the part it is about to read.
#pragma once

#include "basalt/core/copy_crew.hpp"
#include "basalt/core/expert_form.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_uploads.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class ExpertCard {
public:
    static constexpr int kPartExperts = 16;      ///< most of a part
    static constexpr int kUploads = 4;           ///< experts on their way into places beside decoded tokens

    using Size = ExpertSize;
    struct Setup {
        int device = 0;
        cudaStream_t stream = nullptr;           ///< the owner's, on which the experts are read
        size_t blob_bytes = 0;                   ///< the largest expert's bytes and zeros
        int parts = 0;                           ///< of its own
        size_t part_bytes = 0;                   ///< of each: room for one of the largest at least
        size_t scratch_bytes = 0;                ///< the most an expert's form needs
    };
    /// An expert's bytes in host memory. `pinned`: in the RAM tier, in its form there, where the card's link can read them.
    struct Source {
        int32_t expert = 0;
        const uint8_t* from = nullptr;
        bool pinned = false;
    };
    struct Part {
        std::vector<int32_t> experts;            ///< in the order they lie
        Size size;                               ///< of each
        const uint8_t* blob(size_t i) const { return dev + i * stride; }

        uint8_t* dev = nullptr;
        size_t stride = 0;
        cudaEvent_t copied = nullptr, read = nullptr;
    };

    ExpertCard() = default;
    ~ExpertCard() { close(); }
    ExpertCard(const ExpertCard&) = delete;
    ExpertCard& operator=(const ExpertCard&) = delete;

    /// Every call runs with the card current.
    bool open(const Setup& s, std::string& err);
    void close();
    /// From one expert to the next in a part.
    static size_t stride(const Size& s) { return (s.bytes + s.zeros + 255) / 256 * 256; }
    /// A ring's, with room for the kernels' last loads behind it.
    static size_t ring_bytes(int parts, size_t part_bytes) { return static_cast<size_t>(parts) * part_bytes + ExpertCache::kReadPast; }

    /// One place for each of `from`, as large as it and filled with it, any host memory.
    struct Resident {
        const uint8_t* from = nullptr;
        Size size;
    };
    bool fill(const std::vector<Resident>& from, int64_t n_layers, int64_t n_expert, std::string& err);
    int64_t places() const { return cache_.slots(); }
    int64_t bytes() const { return cache_.bytes(); }
    uint8_t* place(int32_t p) { return cache_.device_slot(p); }
    /// Whether the experts in the places, and those take() gives, lie in RAM's form, for a tier whose experts have one.
    bool ram_form() const { return ram_form_; }
    /// Turns them, beside the owner's stream until settled(). `sizes`: by place, its expert's. Nothing may be ahead in the
    /// ring or on its way into a place.
    bool turn(const std::vector<Size>& sizes, bool ram_form, std::string& err);
    /// Whether place `p` holds the expert last sent there.
    bool holds(int32_t p) const { return uploads_.holds(p); }
    ExpertUploads& uploads() { return uploads_; }

    /// Bytes a second its link brings from page-locked memory, timed over the ring; nothing may be ahead in it.
    bool time_link(double& speed, std::string& err);

    /// The experts of a size that a part holds.
    int fit(const Size& s) const { return static_cast<int>(std::min<size_t>(kPartExperts, s_.part_bytes / stride(s))); }
    /// Fills the ring's next part, at most fit() of one size and at most parts() of them ahead of take().
    bool send(const std::vector<Source>& experts, Size size, std::string& err);
    int parts() const { return parts_; }
    /// `parts` more in memory of the owner's, which has other uses: the ring has them while use_more(true) says so.
    bool more_parts(uint8_t* at, int parts, std::string& err);
    /// Waits for the ring's copies and those of done(), so nothing of them reaches memory that changes its use.
    bool use_more(bool yes, std::string& err);
    /// Parts sent and not taken.
    int ahead() const { return ahead_; }
    void forget_ahead() { ahead_ = 0; }
    /// The experts in those parts that the link has yet to bring.
    int on_way() const;
    /// The oldest part sent, for one read: wait() before the first kernel that reads it, done() behind the last. A part
    /// nothing reads needs neither.
    Part& take();
    bool wait(const Part& p, std::string& err);
    bool done(const Part& p, std::string& err);
    /// done(), and the part's experts that stay: each takes its place, whose expert first goes back to `keep` (null: it is
    /// in host memory already). Beside the owner's stream, which may not read those places again before settled().
    struct Stay {
        size_t at = 0;                           ///< in the part
        int32_t place = 0;
        uint8_t* keep = nullptr;                 ///< page-locked
        Size keep_size;                          ///< the leaving expert's
    };
    bool done(const Part& p, const std::vector<Stay>& stay, std::string& err);
    bool settled(std::string& err);

private:
    struct HostPart {                            ///< for bytes the link cannot read where they are
        uint8_t* mem = nullptr;
        cudaEvent_t copied = nullptr;
    };
    static constexpr int kHostParts = 3;
    static constexpr int kCopyHelpers = 3;
    bool ready(HostPart& h, std::string& err);
    bool ram_form_ = false;

    Setup s_;
    ExpertCache cache_;
    ExpertUploads uploads_;
    CopyCrew crew_;
    cudaStream_t copy_ = nullptr, stay_ = nullptr;
    uint8_t *ring_mem_ = nullptr, *scratch_ = nullptr;   ///< scratch_: stay_'s
    std::vector<Part> ring_;                 ///< its own parts, then those of more_parts()
    int parts_ = 0;                          ///< in use, the first ones
    HostPart host_[kHostParts];
    unsigned next_ = 0, next_host_ = 0;
    int ahead_ = 0;
};

}  // namespace basalt::core
