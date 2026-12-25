// src/oldgpu/load_kernels.hpp - kernels made ready while nothing is queued.
//
// The driver copies a kernel's code to the card before its first launch, and that copy waits for every upload queued there.
#pragma once

void ggml_cuda_func_load(const void* symbol);   // prefill/mmq/mmq_host.cu

namespace basalt::oldgpu {

/// Loads these kernels on the current device, where the driver can (CUDA 12.4 and later).
template <class... Kernels>
void load_kernels(Kernels*... kernels) {
    (ggml_cuda_func_load(reinterpret_cast<const void*>(kernels)), ...);
}

}  // namespace basalt::oldgpu
