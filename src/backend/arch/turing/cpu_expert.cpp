// src/backend/arch/turing/cpu_expert.cpp - Turing wrapper for the shared host CPU expert engine.
//
// The actual execution (plan validation, grouped multi-threaded schedule, AVX2 Q4_0/Q8_0/Q4_K/IQ4_XS kernels and
// scalar fallback) lives in src/backend/common/cpu_expert_engine.cpp / cpu_expert_avx2.cpp and is shared by all four
// old-GPU backends. Keeping this file as a thin wrapper preserves the per-arch OpTable::cpu contract and error prefix.
#include "turing.hpp"

#include "backend/common/cpu_expert_run.hpp"

namespace basalt::backend::arch::turing {

Result cpu_expert_decode_op(Device& /*device*/, const CpuExpertArgs& args) {
    return common::run_cpu_expert(args, "turing");
}
Result cpu_expert_prompt_op(Device& /*device*/, const CpuExpertArgs& args) {
    return common::run_cpu_expert(args, "turing");
}

}  // namespace basalt::backend::arch::turing
