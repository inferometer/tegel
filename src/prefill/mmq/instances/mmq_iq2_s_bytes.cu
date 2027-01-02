// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for IQ2_S with tiles of bytes (mmq_common.cuh, MMQ_TYPE_IQ2_S_BYTES).
#include "../mmq_pair.cuh"

DECL_MMQ_CASE(MMQ_TYPE_IQ2_S_BYTES);
DECL_MMQ_PAIR(MMQ_TYPE_IQ2_S_BYTES);
