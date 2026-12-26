// src/oldgpu/down_by_column.hpp - the RAM tier's form of ungated experts whose down matrix has an order by columns
// (expert_math::ByColumn; MXFP4: mxfp4_columns.hpp, Q4_0: q4_columns.hpp): of that matrix a product reads only the columns
// whose hidden value is not zero. A type that gets such an order gets it here, for every model's experts.
#pragma once

#include "basalt/core/expert_form.hpp"

namespace basalt::oldgpu {

/// A down matrix [n_out][n_in] of a GGUF type.
struct DownShape {
    int type = 0, n_out = 0, n_in = 0;
    size_t bytes() const;
    /// The type has an order by columns in this size.
    bool has_columns() const;
    bool operator==(const DownShape&) const = default;
};

class DownByColumn final : public core::ExpertForm {
public:
    /// The down matrix, which has_columns(), is an expert's last part and begins at `down_at`.
    DownByColumn(const DownShape& down, size_t down_at) : down_(down), at_(down_at) {}
    void from_file(uint8_t* expert, std::vector<uint8_t>& room) const override;
    size_t scratch_bytes() const override { return kBatch * down_.bytes(); }
    cudaError_t turn(cudaStream_t s, uint8_t* experts, size_t stride, int n, bool to_ram_form, uint8_t* scratch) const override;
    Range turned() const override { return {at_, down_.bytes()}; }
    cudaError_t turn_from(cudaStream_t s, const uint8_t* from, size_t from_stride, uint8_t* experts, size_t stride, int n, bool to_ram_form) const override;
    cudaError_t to_ram(cudaStream_t s, const uint8_t* expert, uint8_t* ram, uint8_t* scratch) const override;

    bool is(const DownShape& down, size_t down_at) const { return down == down_ && down_at == at_; }

private:
    DownShape down_;
    size_t at_ = 0;
};

}  // namespace basalt::oldgpu
