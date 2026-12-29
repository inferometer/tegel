// src/oldgpu/invalid_flag.hpp - a word that the card sets when a row it sums holds infinity or NaN: in a dense model no router looks
// at a prompt's rows, and the row a token is drawn from need not show what another row lost.
#pragma once

#include "basalt/core/invalid_number.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

class InvalidFlag {
public:
    InvalidFlag() = default;
    InvalidFlag(const InvalidFlag&) = delete;
    InvalidFlag& operator=(const InvalidFlag&) = delete;
    ~InvalidFlag() {
        if (word_ != nullptr) cudaFreeHost(const_cast<int32_t*>(word_));
    }
    cudaError_t open() {
        void* p = nullptr;
        const cudaError_t e = cudaHostAlloc(&p, sizeof(int32_t), cudaHostAllocMapped);
        if (e != cudaSuccess) return e;
        word_ = static_cast<int32_t*>(p);
        *word_ = 0;
        return e;
    }
    /// For the kernels, which write it only for an invalid row.
    int32_t* card() const { return const_cast<int32_t*>(word_); }
    /// False with `err` once for whatever the finished work has raised. The cells such rows left hold NaN: a read over them raises it again.
    bool none(std::string& err) {
        if (word_ == nullptr || *word_ == 0) return true;
        *word_ = 0;
        return err = core::invalid_number("the layers"), false;
    }

private:
    volatile int32_t* word_ = nullptr;   // page-locked, where the card writes too
};

}  // namespace basalt::oldgpu
