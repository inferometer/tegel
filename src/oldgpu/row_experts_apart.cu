// src/oldgpu/row_experts_apart.cu - the first products of row_experts.hpp for experts whose gate and up rows have two types, a
// matrix a launch. A module of their own, as the kernels of the other experts get slower with theirs.
#include "oldgpu/row_fp4.cuh"
#include "oldgpu/row_steps.cuh"

namespace basalt::oldgpu {

bool launch_apart(QuantFormat f, cudaStream_t s, const ApartStep& p, const mx::Runs& r) {
    switch (f) {
#define LAUNCH(F) \
    case QuantFormat::F: return launch<QuantFormat::F>(s, p, r), true;
        OLDGPU_PLAIN_ROW_FORMATS(LAUNCH)
        LAUNCH(MXFP4)
        LAUNCH(MXFP8)
#undef LAUNCH
        default: return false;
    }
}

}  // namespace basalt::oldgpu
