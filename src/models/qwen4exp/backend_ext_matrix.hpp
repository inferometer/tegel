// src/models/qwen4exp/backend_ext_matrix.hpp - host-side validation of a WeightPlan / host Matrix into a MatView.
// Shared by backend_ext_host.cpp (reference ops) and backend_ext_kernels.cu (host launcher validation).
#pragma once

#include "basalt/backend/types.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"

#include <string>

namespace basalt::models::qwen4exp::backend_ext::detail {

struct MatView {
    const uint8_t* data = nullptr;
    backend::QuantFormat fmt = backend::QuantFormat::Unknown;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;
    bool as_bf16 = false;   ///< HcPlan::as_bf16
};

inline bool make_mat_view(const void* data, backend::QuantFormat fmt, int64_t rows, int64_t cols, int64_t row_bytes_in,
                          MatView& out, std::string& why, const char* what) {
    if (!linear_format_supported(fmt)) {
        why = std::string("qwen4exp extension: ") + what + " weight format " + backend::quant_format_name(fmt) +
              " is not supported (supported: " + linear_supported_formats() + ")";
        return false;
    }
    if (data == nullptr) {
        why = std::string("qwen4exp extension: ") + what + " weight data is null";
        return false;
    }
    if (rows <= 0 || cols <= 0) {
        why = std::string("qwen4exp extension: ") + what + " weight has invalid rows/cols";
        return false;
    }
    const int64_t packed = math::row_bytes(fmt, cols);
    if (packed <= 0) {
        why = std::string("qwen4exp extension: ") + what + " weight cols " + std::to_string(cols) +
              " are not a whole number of blocks for " + backend::quant_format_name(fmt);
        return false;
    }
    const int64_t stride = row_bytes_in > 0 ? row_bytes_in : packed;
    if (stride < packed) {
        why = std::string("qwen4exp extension: ") + what + " weight row_bytes " + std::to_string(row_bytes_in) +
              " is smaller than the packed row " + std::to_string(packed);
        return false;
    }
    out.data = static_cast<const uint8_t*>(data);
    out.fmt = fmt;
    out.rows = rows;
    out.cols = cols;
    out.row_bytes = stride;
    return true;
}

inline bool make_plan_view(const backend::WeightPlan& plan, MatView& out, std::string& why, const char* what) {
    const backend::QuantFormat fmt =
        plan.device_fmt != backend::QuantFormat::Unknown ? plan.device_fmt : plan.source_fmt;
    return make_mat_view(plan.data, fmt, plan.rows, plan.cols, plan.row_bytes, out, why, what);
}

inline const uint8_t* row_ptr(const MatView& m, int64_t r) { return m.data + r * m.row_bytes; }

}  // namespace basalt::models::qwen4exp::backend_ext::detail
