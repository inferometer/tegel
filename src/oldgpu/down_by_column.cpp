// src/oldgpu/down_by_column.cpp - see down_by_column.hpp.
#include "oldgpu/down_by_column.hpp"

namespace basalt::oldgpu {

void DownByColumn::from_file(uint8_t* expert, std::vector<uint8_t>& room) const {
    room.assign(expert + at_, expert + at_ + down_.bytes());
    mxfp4_to_columns(down_, room.data(), expert + at_);
}

cudaError_t DownByColumn::turn(cudaStream_t s, uint8_t* experts, size_t stride, int n, bool to_ram_form, uint8_t* scratch) const {
    const size_t bytes = down_.bytes();
    const cudaError_t e = cudaMemcpy2DAsync(scratch, bytes, experts + at_, stride, bytes, static_cast<size_t>(n), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    return to_ram_form ? mxfp4_to_columns(s, down_, scratch, bytes, experts + at_, stride, n) : mxfp4_to_rows(s, down_, scratch, bytes, experts + at_, stride, n);
}

cudaError_t DownByColumn::to_ram(cudaStream_t s, const uint8_t* expert, uint8_t* ram, uint8_t* scratch) const {
    const size_t bytes = down_.bytes();
    cudaError_t e = mxfp4_to_columns(s, down_, expert + at_, bytes, scratch, bytes, 1);
    if (e == cudaSuccess) e = cudaMemcpyAsync(ram, expert, at_, cudaMemcpyDeviceToHost, s);
    return e == cudaSuccess ? cudaMemcpyAsync(ram + at_, scratch, bytes, cudaMemcpyDeviceToHost, s) : e;
}

}  // namespace basalt::oldgpu
