// src/oldgpu/host_mlp.hpp - SwiGLU MLPs a card has no room for. Their matrices stay in page-locked host memory: the CPU computes a
// few rows there, and for a prompt's chunk they stream through two places on the card, the next MLP's while one is in use.
#pragma once

#include "oldgpu/dense.hpp"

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
    /// Copies an MLP whose matrices lie anywhere in host memory. A chunk uses them in the order they came.
    bool add(const Mlp& m, std::string& err);
    /// The places on the current card, `place_bytes` each, and what `dense` needs of the matrices.
    bool open(const Dense& dense, size_t place_bytes, std::string& err);

    /// MLP i on the card, ready for the work queued on `s` from here on; `used` follows that work.
    bool on_card(int i, cudaStream_t s, Mlp& m, std::string& err);
    bool used(int i, cudaStream_t s, std::string& err);
    /// y [rows][] from x [rows][] in host memory, with the bits of the card's few rows. `threads` 0: as many as the CPU has cores.
    bool run(int i, const float* x, float* y, int rows, int threads, std::string& err);

private:
    struct Held {
        Mlp m;                           ///< its matrices' offsets in `host` as their addresses
        uint8_t* host = nullptr;
        size_t bytes = 0;
    };
    struct Place {
        uint8_t* p = nullptr;
        int holds = -1;
        cudaEvent_t ready = nullptr, used = nullptr;
    };
    bool bring(int i, int place, std::string& err);
    std::vector<Held> mlps_;
    Place places_[2];
    cudaStream_t link_ = nullptr;
};

}  // namespace basalt::oldgpu
