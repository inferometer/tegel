// tests/core/swapped_form.hpp - a form of experts in RAM that needs no kernel: their halves the other way round.
#pragma once

#include "basalt/core/expert_form.hpp"

#include <algorithm>

class SwappedHalves : public basalt::core::ExpertForm {
public:
    explicit SwappedHalves(size_t bytes) : half_(bytes / 2) {}
    void from_file(uint8_t* e, std::vector<uint8_t>&) const override { std::swap_ranges(e, e + half_, e + half_); }
    size_t scratch_bytes() const override { return kBatch * half_; }
    cudaError_t turn(cudaStream_t s, uint8_t* e, size_t stride, int n, bool, uint8_t* scratch) const override {
        const size_t rows = static_cast<size_t>(n);
        cudaError_t r = cudaMemcpy2DAsync(scratch, half_, e, stride, half_, rows, cudaMemcpyDeviceToDevice, s);
        if (r == cudaSuccess) r = cudaMemcpy2DAsync(e, stride, e + half_, stride, half_, rows, cudaMemcpyDeviceToDevice, s);
        return r == cudaSuccess ? cudaMemcpy2DAsync(e + half_, stride, scratch, half_, half_, rows, cudaMemcpyDeviceToDevice, s) : r;
    }
    Range turned() const override { return {0, 2 * half_}; }
    cudaError_t turn_from(cudaStream_t s, const uint8_t* from, size_t from_stride, uint8_t* e, size_t stride, int n, bool) const override {
        const size_t rows = static_cast<size_t>(n);
        const cudaError_t r = cudaMemcpy2DAsync(e, stride, from + half_, from_stride, half_, rows, cudaMemcpyDeviceToDevice, s);
        return r == cudaSuccess ? cudaMemcpy2DAsync(e + half_, stride, from, from_stride, half_, rows, cudaMemcpyDeviceToDevice, s) : r;
    }
    cudaError_t to_ram(cudaStream_t s, const uint8_t* e, uint8_t* ram, uint8_t*) const override {
        const cudaError_t r = cudaMemcpyAsync(ram, e + half_, half_, cudaMemcpyDeviceToHost, s);
        return r == cudaSuccess ? cudaMemcpyAsync(ram + half_, e, half_, cudaMemcpyDeviceToHost, s) : r;
    }

private:
    size_t half_;
};
