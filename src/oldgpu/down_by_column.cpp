// src/oldgpu/down_by_column.cpp - see down_by_column.hpp.
#include "oldgpu/down_by_column.hpp"

#include "basalt/backend/types.hpp"
#include "oldgpu/mxfp4_columns.hpp"
#include "oldgpu/q4_columns.hpp"

namespace basalt::oldgpu {
namespace {

constexpr int kMxfp4 = static_cast<int>(backend::QuantFormat::MXFP4), kQ4_0 = static_cast<int>(backend::QuantFormat::Q4_0);

/// `n` matrices to columns or back, on the card.
cudaError_t lay(cudaStream_t s, const DownShape& m, bool to_columns, const uint8_t* from, size_t from_stride, uint8_t* to, size_t to_stride, int n) {
    if (m.type == kQ4_0) {
        const Q4Shape q{m.n_out, m.n_in};
        return to_columns ? q4_0_to_columns(s, q, from, from_stride, to, to_stride, n) : q4_0_to_rows(s, q, from, from_stride, to, to_stride, n);
    }
    const Mxfp4Shape x{m.n_out, m.n_in};
    return to_columns ? mxfp4_to_columns(s, x, from, from_stride, to, to_stride, n) : mxfp4_to_rows(s, x, from, from_stride, to, to_stride, n);
}

}  // namespace

size_t DownShape::bytes() const { return type == kQ4_0 ? Q4Shape{n_out, n_in}.bytes() : Mxfp4Shape{n_out, n_in}.bytes(); }

bool DownShape::has_columns() const {
    return type == kQ4_0 ? Q4Shape{n_out, n_in}.has_columns() : type == kMxfp4 && Mxfp4Shape{n_out, n_in}.has_columns();
}

void DownByColumn::from_file(uint8_t* expert, std::vector<uint8_t>& room) const {
    room.assign(expert + at_, expert + at_ + down_.bytes());
    if (down_.type == kQ4_0) q4_0_to_columns(Q4Shape{down_.n_out, down_.n_in}, room.data(), expert + at_);
    else mxfp4_to_columns(Mxfp4Shape{down_.n_out, down_.n_in}, room.data(), expert + at_);
}

cudaError_t DownByColumn::turn(cudaStream_t s, uint8_t* experts, size_t stride, int n, bool to_ram_form, uint8_t* scratch) const {
    const size_t bytes = down_.bytes();
    const cudaError_t e = cudaMemcpy2DAsync(scratch, bytes, experts + at_, stride, bytes, static_cast<size_t>(n), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    return lay(s, down_, to_ram_form, scratch, bytes, experts + at_, stride, n);
}

cudaError_t DownByColumn::turn_from(cudaStream_t s, const uint8_t* from, size_t from_stride, uint8_t* experts, size_t stride, int n, bool to_ram_form) const {
    return lay(s, down_, to_ram_form, from, from_stride, experts + at_, stride, n);
}

cudaError_t DownByColumn::to_ram(cudaStream_t s, const uint8_t* expert, uint8_t* ram, uint8_t* scratch) const {
    const size_t bytes = down_.bytes();
    cudaError_t e = lay(s, down_, true, expert + at_, bytes, scratch, bytes, 1);
    if (e == cudaSuccess) e = cudaMemcpyAsync(ram, expert, at_, cudaMemcpyDeviceToHost, s);
    return e == cudaSuccess ? cudaMemcpyAsync(ram + at_, scratch, bytes, cudaMemcpyDeviceToHost, s) : e;
}

}  // namespace basalt::oldgpu
