// src/models/nemotronh/glue.hpp - model-owned elementwise glue for the Nemotron-H backend session.
//
// The T0 stage table has no generic embedding/RMSNorm/residual op. These two portable kernels (plain CUDA, no arch
// intrinsics) apply the layer input RMSNorm and the residual add around each backend stage; the token embedding is
// gathered on the host into a pinned staging row and copied to device (the embedding table is not duplicated in VRAM).
#pragma once

#include "basalt/backend/result.hpp"

#include <cstdint>

namespace basalt::models::nemotronh::glue {

/// out[r][c] = x[r][c] * rsqrt(mean_c(x[r]^2) + eps) * w[c]. w is direct (no 1+ offset). out may alias x.
backend::Result rms_norm_rows(const float* x, const float* w, float* out, int rows, int cols, float eps, void* stream);

/// acc[i] += src[i] for count floats. acc and src must not overlap.
backend::Result add_rows(const float* src, float* acc, int64_t count, void* stream);

}  // namespace basalt::models::nemotronh::glue
