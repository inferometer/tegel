// src/oldgpu/down_by_column.hpp - the RAM tier's form of ungated experts with an MXFP4 down matrix: that matrix by columns
// (mxfp4_columns.hpp), of which the CPU's product reads only those whose hidden value is not zero.
#pragma once

#include "basalt/core/expert_form.hpp"
#include "oldgpu/mxfp4_columns.hpp"

namespace basalt::oldgpu {

class DownByColumn final : public core::ExpertForm {
public:
    /// The down matrix is an expert's last part and begins at `down_at`.
    DownByColumn(const Mxfp4Shape& down, size_t down_at) : down_(down), at_(down_at) {}
    void from_file(uint8_t* expert, std::vector<uint8_t>& room) const override;
    size_t scratch_bytes() const override { return kBatch * down_.bytes(); }
    cudaError_t to_card(cudaStream_t s, uint8_t* experts, size_t stride, int n, uint8_t* scratch) const override;
    cudaError_t to_ram(cudaStream_t s, const uint8_t* expert, uint8_t* ram, uint8_t* scratch) const override;

private:
    Mxfp4Shape down_;
    size_t at_ = 0;
};

}  // namespace basalt::oldgpu
