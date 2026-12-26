// src/oldgpu/prompt_host_scaled.cpp - prompt_host's products for the types whose 32 values share one scale: Q4_0, IQ4_NL
// and MXFP4. The card unpacks their weights to bytes and keeps the scale as a float (mmq_load_tiles.cuh); a step's integer
// dot times that scale is fused with the row's scale into the sum, steps in ascending order (mmq_vec_dot.cuh, layout D4).
#include "oldgpu/prompt_host.hpp"

#include "oldgpu/prompt_host_isa.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::oldgpu::prompt_host {

const ScaledForm* scaled_form(backend::QuantFormat f) {
    // 32 values: the scale, then 16 bytes whose low halves are values 0 to 15 and whose high halves are 16 to 31
    static constexpr ScaledForm kQ4_0{18, 2, {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7}, false};
    static constexpr ScaledForm kIq4Nl{18, 2, {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, false};
    static constexpr ScaledForm kMxfp4{17, 1, {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}, true};
    switch (f) {
        case backend::QuantFormat::Q4_0: return &kQ4_0;
        case backend::QuantFormat::IQ4_NL: return &kIq4Nl;
        case backend::QuantFormat::MXFP4: return &kMxfp4;
        default: return nullptr;
    }
}

bool product_scaled(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const float* scales, float* out) {
    const ScaledForm* form = scaled_form(f);
    if (form == nullptr) return false;
    const int64_t steps = cols / 32;
    for (int64_t r = 0; r < w_rows; ++r) {
        float sum = 0.0f;
        for (int64_t j = 0; j < steps; ++j) {
            const uint8_t* p = w + (r * steps + j) * form->bytes;
            const uint8_t* q = p + form->head;
            const int8_t* c = codes + j * 32;
            int dot = 0;
            for (int i = 0; i < 16; ++i) dot += form->values[q[i] & 15] * c[i] + form->values[q[i] >> 4] * c[16 + i];
            sum = std::fmaf(static_cast<float>(dot) * form->scale(p), scales[j], sum);
        }
        out[r] = sum;
    }
    return true;
}

/// The steps keep product_scaled's order and operation for every output value; a step's integer dot is the same sum of
/// integers whichever way the matrix lies.
bool product_columns(backend::QuantFormat f, const uint8_t* w, int64_t n_out, int64_t cols, const int8_t* codes, const float* scales, float* out) {
    if (f != backend::QuantFormat::MXFP4 && f != backend::QuantFormat::Q4_0) return false;
    const ScaledForm& form = *scaled_form(f);
    const int64_t steps = cols / 32;
    const uint8_t* lanes = w + steps * n_out * form.head;
    std::vector<int> dot(static_cast<size_t>(n_out));
    for (int64_t r = 0; r < n_out; ++r) out[r] = 0.0f;
    for (int64_t j = 0; j < steps; ++j) {
        std::fill(dot.begin(), dot.end(), 0);
        for (int64_t l = 0; l < 32; ++l) {
            const int c = codes[j * 32 + l];
            const uint8_t* q = lanes + (l * steps + j) * (n_out / 2);
            for (int64_t r = 0; r < n_out; r += 32)
                for (int i = 0; i < 16; ++i) {
                    dot[static_cast<size_t>(r + i)] += form.values[q[r / 2 + i] & 15] * c;
                    dot[static_cast<size_t>(r + 16 + i)] += form.values[q[r / 2 + i] >> 4] * c;
                }
        }
        for (int64_t r = 0; r < n_out; ++r) out[r] = std::fmaf(static_cast<float>(dot[static_cast<size_t>(r)]) * form.scale(w + (j * n_out + r) * form.head), scales[j], out[r]);
    }
    return true;
}

}  // namespace basalt::oldgpu::prompt_host
