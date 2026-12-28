// src/backend/common/cpu_expert_run.hpp - shared implementation entry point for OpTable::cpu expert execution.
#pragma once

#include "basalt/backend/stages/cpu.hpp"

#include <functional>

namespace basalt::backend::common {

/// Runs one CpuExpertArgs call over host-resident expert blobs. `backend_tag` only prefixes error messages so each
/// arch wrapper keeps its historical error text while sharing the engine and kernels.
Result run_cpu_expert(const CpuExpertArgs& args, const char* backend_tag);

/// A packed matrix in host memory.
struct CpuMatrix {
    QuantFormat fmt = QuantFormat::Unknown;
    const uint8_t* w = nullptr;
    int n_out = 0, n_in = 0;
    float scale = 1.0f;   ///< a factor of every output
};
/// y [rows][] = down (silu(gate x) * up x) with the bits of an expert's rows, each matrix in a format of its own.
Result run_cpu_swiglu(const CpuMatrix& gate, const CpuMatrix& up, const CpuMatrix& down, const float* x, float* y, int rows, int n_threads);

/// The threads that compute experts when none are asked for: one for each of `cores` physical cores, or under a quota (in CPUs,
/// 0: none) as many as fit it beside the caller. A group that has spent its quota stands still until the next period.
int cpu_pool_threads(int cores, double quota);
/// The threads run_cpu_tasks() has for `n_threads`.
int cpu_task_threads(int n_threads);
/// --pool-workers: what a call without a number of its own takes from now on; 0: cpu_pool_threads().
void set_cpu_threads(int n);

/// task(i) for every i below `n`, each once, on the threads that compute experts (`n_threads` of them, 0: the default);
/// returns when all are done.  They are taken in the order of their numbers, so the longest go first.  A task neither
/// calls the pool again (its threads are held until all are done) nor throws.
void run_cpu_tasks(int n_threads, int n, const std::function<void(int)>& task);

/// Whether the CPU has vector rows for matrices `cols` values wide in `fmt`. The log says it once a type and width when it has
/// not: a runtime asks while it loads, for every matrix the CPU may compute.
bool cpu_rows_fast(QuantFormat fmt, int cols);

}  // namespace basalt::backend::common
