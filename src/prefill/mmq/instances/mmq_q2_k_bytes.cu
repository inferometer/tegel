// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for Q2_K with tiles of bytes (mmq_common.cuh, MMQ_TYPE_Q2_K_BYTES).
#include "../mmq_pair.cuh"

DECL_MMQ_CASE(MMQ_TYPE_Q2_K_BYTES);
DECL_MMQ_PAIR(MMQ_TYPE_Q2_K_BYTES);
