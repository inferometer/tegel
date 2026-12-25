// src/oldgpu/prompt_host_isa.hpp - prompt_host's products as one instruction set computes them; prompt_host.cpp picks.
#pragma once

#include <cstdint>

namespace basalt::oldgpu::prompt_host {

void products_iq4_xs_avx2(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_q4_k_avx2(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

}  // namespace basalt::oldgpu::prompt_host
