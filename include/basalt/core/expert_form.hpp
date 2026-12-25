// include/basalt/core/expert_form.hpp - experts that lie in RAM in another order of the same bytes than in the file and on a
// card, because the CPU's product is faster with it.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

class ExpertForm {
public:
    static constexpr int kBatch = 4;             ///< experts a to_card() call takes at most

    virtual ~ExpertForm() = default;
    /// The file's order to RAM's, in place; `room` is the thread's scratch memory.
    virtual void from_file(uint8_t* expert, std::vector<uint8_t>& room) const = 0;

    /// Device bytes of `scratch` below. Its calls run one after another.
    virtual size_t scratch_bytes() const = 0;
    /// `n` experts `stride` bytes apart on the card, as they came from RAM, to the card's order, in place.
    virtual cudaError_t to_card(cudaStream_t s, uint8_t* experts, size_t stride, int n, uint8_t* scratch) const = 0;
    /// The card's expert to `ram`, page-locked.
    virtual cudaError_t to_ram(cudaStream_t s, const uint8_t* expert, uint8_t* ram, uint8_t* scratch) const = 0;
};

/// An expert's bytes, the zeros a card keeps after them for kernels that read on past the last row, and its form in RAM
/// (null: the file's).
struct ExpertSize {
    size_t bytes = 0, zeros = 0;
    const ExpertForm* form = nullptr;
};

}  // namespace basalt::core
