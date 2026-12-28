// src/oldgpu/routing_host.cpp - route_rows on the host (routing.hpp): the reference of the card's kernel, and the router a
// host thread runs on rows it has before the card does. No CUDA.
#include "oldgpu/routing.hpp"

#include "backend/common/expert_math.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace basalt::oldgpu {
namespace em = backend::expert_math;

void route_rows_host(const RouteRule& u, const float* logits, int rows, int32_t* ids, float* weights) {
    if (u.n_expert < 1 || u.n_expert > 512 || u.k < 1 || u.k > 16 || u.k > u.n_expert) throw std::runtime_error("route_rows: up to 512 experts, of which up to 16 a row");
    const int n = u.n_expert, k = u.k;
    const size_t stride = static_cast<size_t>(u.stride > 0 ? u.stride : n);
    std::vector<float> val(static_cast<size_t>(n)), key(static_cast<size_t>(n));
    for (int r = 0; r < rows; ++r) {
        const float* l = logits + static_cast<size_t>(r) * stride;
        float top = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n; ++e) {
            const size_t i = static_cast<size_t>(e);
            val[i] = u.gate == RouteRule::Gate::softmax ? l[e] : u.gate == RouteRule::Gate::sigmoid ? 1.0f / em::one_plus_exp_neg(l[e]) : std::sqrt(em::softplus(l[e]));
            key[i] = val[i];
            if (u.bias != nullptr) key[i] = key[i] + u.bias[e];
            if (u.prior != nullptr) key[i] = key[i] + u.prior[e];
            top = std::fmax(top, l[e]);
        }
        float picked[16];
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            int best = 0;
            for (int e = 1; e < n; ++e)
                if (key[static_cast<size_t>(e)] > key[static_cast<size_t>(best)]) best = e;
            ids[static_cast<size_t>(r) * k + j] = best;
            key[static_cast<size_t>(best)] = -std::numeric_limits<float>::infinity();
            picked[j] = u.gate == RouteRule::Gate::softmax ? em::exp_any(val[static_cast<size_t>(best)] - top) : val[static_cast<size_t>(best)];
            sum += picked[j];
        }
        if (!u.norm && u.gate == RouteRule::Gate::softmax) {
            sum = 0.0f;
            for (int e = 0; e < n; ++e) sum += em::exp_any(l[e] - top);
        }
        for (int j = 0; j < k; ++j) {
            float w = picked[j];
            if (u.norm || u.gate == RouteRule::Gate::softmax) w = w / (sum + 1e-20f);
            w = w * u.scale;
            if (u.expert_scale != nullptr) w = w * u.expert_scale[ids[static_cast<size_t>(r) * k + j]];
            weights[static_cast<size_t>(r) * k + j] = w;
        }
    }
}

}  // namespace basalt::oldgpu
