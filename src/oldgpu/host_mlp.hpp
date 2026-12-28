// src/oldgpu/host_mlp.hpp - SwiGLU MLPs a card has no room for. Their matrices stay in host memory, page-locked as far as the
// driver does it: the CPU computes a few rows there, and for a prompt's chunk they stream through two places on the card, the
// next MLP's while one is in use.
// A few rows use both at once: the link brings the MLPs the layers will reach only after the copy is done, the CPU computes
// those before them, by the times both took so far. The bits are the same on either side (share_with_cpu).
// Who has a part in a window of several rows is calculated from those times (mlp_pace.hpp).
#pragma once

#include "oldgpu/dense.hpp"
#include "oldgpu/mlp_pace.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::oldgpu {

/// y = down (silu(gate x) * up x).
struct Mlp {
    Matrix gate, up, down;
};
/// Sets Matrix::on_cpu where the card has rows with the CPU's bits. A model that may keep an MLP in host memory calls it for all of
/// them, so that the output does not depend on which one that is.
void share_with_cpu(Mlp& m);

class HostMlps {
public:
    HostMlps() = default;
    ~HostMlps();
    HostMlps(const HostMlps&) = delete;
    HostMlps& operator=(const HostMlps&) = delete;
    /// What an MLP takes, in host memory or as a place on the card.
    static size_t bytes(const Mlp& m);
    /// What all of them take in host memory.
    uint64_t held() const;
    /// Copies an MLP whose matrices lie anywhere in host memory. A chunk uses them in the order they came. `lock` false: into
    /// memory as it is when the driver refuses to lock it.
    bool add(const Mlp& m, std::string& err, bool lock = true);
    /// The places on the current card, `place_bytes` each, and what `dense` needs of the matrices.
    bool open(const Dense& dense, size_t place_bytes, std::string& err);

    /// MLP i on the card, ready for the work queued on `s` from here on; `used` follows that work.
    bool on_card(int i, cudaStream_t s, Mlp& m, std::string& err);
    bool used(int i, cudaStream_t s, std::string& err);
    /// Who computes the up to kFew rows of MLP i, the layers taking the MLPs in their order: `card` with `m` as on_card()
    /// gives it and used() behind it, or the CPU with run(). Three ways serve a row count: the CPU alone, the link alone,
    /// or both with the link sent ahead. For a single row, which every token without drafts is, each is tried for a few
    /// walks through the MLPs, the quickest is kept, and the trial comes again every kEvery walks: a PC on which a way
    /// loses walks it 3 times in 1,024. Several rows take the link alone or both, by MlpPace::way(): a drafter's windows
    /// have many lengths, and a length must not cost walks of its own.
    bool few(int i, int rows, cudaStream_t s, Mlp& m, bool& card, std::string& err);
    static constexpr int kFew = MlpPace::kMost;
    /// y [rows][] from x [rows][] in host memory, with the bits of the card's few rows. `threads` 0: as many as the CPU has cores.
    bool run(int i, const float* x, float* y, int rows, int threads, std::string& err);

private:
    struct Held {
        Mlp m;                           ///< its matrices' offsets in `host` as their addresses
        uint8_t* host = nullptr;
        size_t bytes = 0;
        bool locked = true;
    };
    struct Place {
        uint8_t* p = nullptr;
        int holds = -1;
        cudaEvent_t begun = nullptr, ready = nullptr, used = nullptr;
        double due = 0;                  ///< when its copy should be done, by the host's clock
        bool timed = true;               ///< the copy's time is in link_byte_
        bool wanted = false;             ///< brought for a few rows that have not come by yet
    };
    static bool take(Held& h, bool lock, std::string& err);
    bool bring(int i, int place, std::string& err);
    /// Sends the link to the first MLPs behind `i` that the layers reach after their copies are done.
    bool send_ahead(int i, int rows, bool card, double now, std::string& err);
    void copied(Place& p);
    std::vector<Held> mlps_;
    Place places_[2];
    cudaStream_t link_ = nullptr;
    using Way = MlpPace::Way;
    static constexpr Way kCpu = MlpPace::kCpu, kBoth = MlpPace::kBoth, kLink = MlpPace::kLink, kWays = MlpPace::kWays;
    struct Trial {                       ///< of single rows
        Way way = kCpu, best = kCpu;     ///< in use, and the quickest so far
        double least[kWays] = {};        ///< a walk's shortest time in this trial, 0: not walked
        int left = kWalks;               ///< walks left on `way` in the trial; 0: settled on `best`
        int settled = 0;                 ///< walks since the trial
    };
    static constexpr int kWalks = 3;     ///< of a way in a trial; the first, with the way before still in the places, does not count
    static constexpr int kEvery = 1024;  ///< walks between trials
    /// A walk of a single row through the MLPs took `s`, to the start of the next one.
    void walked(double s);
    Trial trial_;
    int walk_at_ = -1, walk_rows_ = 0;   ///< the walk under way: the MLP it saw last, and its rows
    double walk_from_ = 0;
    double link_byte_ = 0;               ///< seconds a byte takes over the link
    double link_free_ = 0;               ///< when the link has nothing left to copy
    MlpPace pace_;                       ///< the CPU's seconds for an MLP's byte, by rows
    double between_[kFew + 1] = {};      ///< seconds of the layers between two MLPs, by rows; 0: not seen yet
    int last_ = -1, last_rows_ = 0;      ///< the MLP a few rows saw last, and when they were done with it
    double left_ = 0;
};

}  // namespace basalt::oldgpu
