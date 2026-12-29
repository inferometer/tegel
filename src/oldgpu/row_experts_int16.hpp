// src/oldgpu/row_experts_int16.hpp - row_experts (row_experts.hpp) with the inputs of both products in 16 bits: a step for every
// 32 values, a group's product one exact integer, the sums in the order of backend/common/cpu_int16_rows.hpp, whose bits an
// expert has here too, alone or beside others.
#pragma once

#include "oldgpu/row_experts.hpp"

namespace basalt::oldgpu {

/// Whether a layer's experts have these products on the cards and on this CPU: 15 types, whole blocks, the matrices where the
/// kernels can read them.
bool experts_int16_take(const ExpertShape& e, const ExpertLayer& l);
/// The bytes of `code_room` for `rows` rows of x and `items` items.
size_t experts_int16_bytes(const ExpertShape& e, int rows, int items);
/// As row_experts, for x [rows][n_in]. The card needs byte dot products (sm_61).
bool row_experts_int16(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const backend::mx::Item* items, backend::mx::Item* on_card,
                       const backend::mx::Runs& runs, const float* x, int rows, float* h, float* out, void* code_room, std::string& err);

}  // namespace basalt::oldgpu
