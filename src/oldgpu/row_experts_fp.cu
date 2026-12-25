// src/oldgpu/row_experts_fp.cu - the products of row_experts.hpp in NVFP4, MXFP4 and MXFP8, a module of their own.
#include "oldgpu/row_fp4.cuh"
#include "oldgpu/row_steps.cuh"

namespace basalt::oldgpu {

bool launch_fp(QuantFormat f, cudaStream_t s, const ExpertStep& p, const mx::Runs& r) {
    switch (f) {
#define LAUNCH(F) \
    case QuantFormat::F: return launch<QuantFormat::F>(s, p, r), true;
        OLDGPU_FP_ROW_FORMATS(LAUNCH)
#undef LAUNCH
        default: return false;
    }
}

}  // namespace basalt::oldgpu
