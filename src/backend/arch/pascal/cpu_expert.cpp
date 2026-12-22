// src/backend/arch/pascal/cpu_expert.cpp - Pascal wrapper for the shared host CPU expert engine.
//
// The actual execution (plan validation, grouped multi-threaded schedule, AVX2 Q4_0/Q8_0/Q4_K/IQ4_XS kernels and
// scalar fallback) lives in src/backend/common/cpu_expert_engine.cpp / cpu_expert_avx2.cpp and is shared by all four
// old-GPU backends. Keeping this file as a thin wrapper preserves the per-arch OpTable::cpu contract and error prefix.
#include "pascal.hpp"

#include "backend/common/cpu_expert_run.hpp"

namespace basalt::backend::arch::pascal {

Result cpu_expert_decode_op(Device& /*device*/, const CpuExpertArgs& args) {
    return common::run_cpu_expert(args, "pascal");
}
Result cpu_expert_prompt_op(Device& /*device*/, const CpuExpertArgs& args) {
    return common::run_cpu_expert(args, "pascal");
}

}  // namespace basalt::backend::arch::pascal
