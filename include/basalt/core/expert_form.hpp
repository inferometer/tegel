// include/basalt/core/expert_form.hpp - experts that lie in RAM in another order of the same bytes than in the file, because
// the CPU's product is faster with it. A card keeps its experts in either.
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
    /// `n` experts `stride` bytes apart on the card from RAM's order to the file's (`to_ram_form` false) or back, in place.
    virtual cudaError_t turn(cudaStream_t s, uint8_t* experts, size_t stride, int n, bool to_ram_form, uint8_t* scratch) const = 0;
    /// The bytes of an expert that its two forms hold differently; none: only turn() changes a form.
    struct Range {
        size_t at = 0, bytes = 0;
    };
    virtual Range turned() const { return {}; }
    /// turn() for `n` experts whose turned() bytes lie apart from them, `from_stride` apart at `from`, in the other form.
    virtual cudaError_t turn_from(cudaStream_t /*s*/, const uint8_t* /*from*/, size_t /*from_stride*/, uint8_t* /*experts*/, size_t /*stride*/, int /*n*/,
                                  bool /*to_ram_form*/) const {
        return cudaErrorNotSupported;
    }
    /// The card's expert, in the file's order, to `ram`, page-locked.
    virtual cudaError_t to_ram(cudaStream_t s, const uint8_t* expert, uint8_t* ram, uint8_t* scratch) const = 0;
};

/// An expert's bytes, the zeros a card keeps after them for kernels that read on past the last row, and its form in RAM
/// (null: the file's).
struct ExpertSize {
    size_t bytes = 0, zeros = 0;
    const ExpertForm* form = nullptr;

    /// An expert on the card, in RAM's form or not, to page-locked `ram`.
    cudaError_t to_ram(cudaStream_t s, const uint8_t* expert, bool in_ram_form, uint8_t* ram, uint8_t* scratch) const {
        return form != nullptr && !in_ram_form ? form->to_ram(s, expert, ram, scratch) : cudaMemcpyAsync(ram, expert, bytes, cudaMemcpyDeviceToHost, s);
    }
};

}  // namespace basalt::core
