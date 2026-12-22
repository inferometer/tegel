// src/backend/arch/turing/kernels/sample_kernels.cu - generic sampler stage for Turing (sm_75; sm_75-safe
// shared-memory reductions, no sm_80+ intrinsics).
//
// Supports greedy and stochastic draws (temperature, top-k, top-p, min-p, repetition penalty, logit bias/allow mask,
// optional top_ids output) with deterministic splitmix64 counter-based RNG seeded by (row_seeds[row] or seed,
// row_counters[row] or 0). Greedy without penalties/top_ids needs no scratch; other modes require
// rows * n_vocab * 4 bytes of scratch for per-row probabilities. Selection loops are single-thread on scratch
// (correctness-first; M4 can replace with parallel/radix selection).
#include "../turing.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::turing {
namespace {

struct SampleDev {
    const float* logits;
    int n_vocab;
    int rows;
    bool greedy;
    int top_k;
    float top_p;
    float min_p;
    float temperature;
    float repetition_penalty;
    int penalty_last_n;
    uint64_t seed;
    const float* logit_bias;
    const uint32_t* allow_mask;
    int32_t* tokens;
    const int32_t* history;
    int history_len;
    const uint64_t* row_seeds;
    const uint64_t* row_counters;
    int* top_ids;
    int n_top;
    float* scratch;
};

__device__ __forceinline__ float eff_logit(const SampleDev& d, int64_t row, int j, bool apply_history) {
    float v = d.logits[row * d.n_vocab + j];
    if (d.logit_bias != nullptr) v += d.logit_bias[j];
    if (d.allow_mask != nullptr) {
        // Matches basalt/kernels/sampler.hpp: bit (j & 31) of word (j >> 5) == 0 bans the token (-inf).
        const uint32_t word = d.allow_mask[j >> 5];
        if ((word & (1u << (j & 31))) == 0) v = -3.402823466e+38F;
    }
    if (apply_history && d.history != nullptr && d.repetition_penalty != 1.0f && d.history_len > 0) {
        const int n = d.penalty_last_n > 0 && d.penalty_last_n < d.history_len ? d.penalty_last_n : d.history_len;
        for (int i = 0; i < n; ++i) {
            const int tok = d.history[d.history_len - n + i];
            if (tok == j) {
                v = v > 0.0f ? v / d.repetition_penalty : v * d.repetition_penalty;
                break;
            }
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Pure greedy argmax (bias/mask applied on the fly, no history penalties), tie-break lowest index.
__global__ void __launch_bounds__(128) sample_greedy_kernel(SampleDev d) {
    __shared__ float red_v[128];
    __shared__ int red_i[128];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= d.rows) return;
    const int tid = threadIdx.x;
    float best_v = -3.402823466e+38F;
    int best_i = 0;
    for (int j = tid; j < d.n_vocab; j += blockDim.x) {
        const float v = eff_logit(d, row, j, false);
        if (v > best_v || (v == best_v && j < best_i)) {
            best_v = v;
            best_i = j;
        }
    }
    red_v[tid] = best_v;
    red_i[tid] = best_i;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = red_v[tid + s];
            const int oi = red_i[tid + s];
            if (ov > red_v[tid] || (ov == red_v[tid] && oi < red_i[tid])) {
                red_v[tid] = ov;
                red_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) d.tokens[row] = red_i[0];
}

// General sampler using `scratch` [rows][n_vocab] floats.
__global__ void __launch_bounds__(256) sample_general_kernel(SampleDev d) {
    __shared__ float red[256];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= d.rows) return;
    const int tid = threadIdx.x;
    float* s = d.scratch + static_cast<int64_t>(row) * d.n_vocab;

    // 1) copy logits with bias/mask; history penalty handled by thread 0 (unique first occurrence per token).
    for (int j = tid; j < d.n_vocab; j += blockDim.x) s[j] = eff_logit(d, row, j, false);
    __syncthreads();
    if (tid == 0 && d.history != nullptr && d.repetition_penalty != 1.0f && d.history_len > 0) {
        const int n = d.penalty_last_n > 0 && d.penalty_last_n < d.history_len ? d.penalty_last_n : d.history_len;
        for (int i = 0; i < n; ++i) {
            const int tok = d.history[d.history_len - n + i];
            if (tok < 0 || tok >= d.n_vocab) continue;
            bool seen = false;
            for (int q = 0; q < i; ++q)
                if (d.history[d.history_len - n + q] == tok) {
                    seen = true;
                    break;
                }
            if (seen) continue;
            const float v = s[tok];
            s[tok] = v > 0.0f ? v / d.repetition_penalty : v * d.repetition_penalty;
        }
    }
    __syncthreads();

    if (d.greedy) {
        float best_v = -3.402823466e+38F;
        for (int j = tid; j < d.n_vocab; j += blockDim.x)
            if (s[j] > best_v) best_v = s[j];
        red[tid] = best_v;
        __syncthreads();
        for (int k = 128; k > 0; k >>= 1) {
            if (tid < k && red[tid + k] > red[tid]) red[tid] = red[tid + k];
            __syncthreads();
        }
        const float mx = red[0];
        // Non-matching threads must not contribute token 0 to the min reduction below: use n_vocab as the sentinel
        // so the lowest index equal to the max wins (all threads with j >= n_vocab or no max keep the sentinel).
        int best_i = d.n_vocab;
        for (int j = tid; j < d.n_vocab; j += blockDim.x)
            if (s[j] == mx) {
                best_i = j;
                break;
            }
        red[tid] = static_cast<float>(best_i);
        __syncthreads();
        for (int k = 128; k > 0; k >>= 1) {
            if (tid < k && red[tid + k] < red[tid]) red[tid] = red[tid + k];
            __syncthreads();
        }
        if (tid == 0)
            d.tokens[row] = red[0] < static_cast<float>(d.n_vocab) ? static_cast<int32_t>(red[0]) : 0;
        if (d.top_ids != nullptr && d.n_top > 0) {
            __syncthreads();
            if (tid == 0) {
                int* out = d.top_ids + static_cast<int64_t>(row) * d.n_top;
                for (int k = 0; k < d.n_top; ++k) {
                    int best = -1;
                    float bv = -3.402823466e+38F;
                    for (int j = 0; j < d.n_vocab; ++j) {
                        if (s[j] > bv) {
                            bv = s[j];
                            best = j;
                        }
                    }
                    out[k] = best < 0 ? 0 : best;
                    if (best >= 0) s[best] = -3.402823466e+38F;
                }
            }
        }
        return;
    }

    // 2) temperature + softmax.
    const float temp = d.temperature > 0.0f ? d.temperature : 1.0f;
    float mx = -3.402823466e+38F;
    for (int j = tid; j < d.n_vocab; j += blockDim.x) {
        s[j] /= temp;
        if (s[j] > mx) mx = s[j];
    }
    red[tid] = mx;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (tid < k && red[tid + k] > red[tid]) red[tid] = red[tid + k];
        __syncthreads();
    }
    const float maxv = red[0];
    float sum = 0.0f;
    for (int j = tid; j < d.n_vocab; j += blockDim.x) {
        const float e = expf(s[j] - maxv);
        s[j] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (tid < k) red[tid] += red[tid + k];
        __syncthreads();
    }
    const float inv_sum = red[0] > 0.0f ? 1.0f / red[0] : 0.0f;
    float max_p = 0.0f;
    for (int j = tid; j < d.n_vocab; j += blockDim.x) {
        s[j] *= inv_sum;
        if (s[j] > max_p) max_p = s[j];
    }
    red[tid] = max_p;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (tid < k && red[tid + k] > red[tid]) red[tid] = red[tid + k];
        __syncthreads();
    }
    max_p = red[0];
    __syncthreads();

    // 3) min_p filter.
    if (d.min_p > 0.0f) {
        const float thresh = d.min_p * max_p;
        for (int j = tid; j < d.n_vocab; j += blockDim.x)
            if (s[j] < thresh) s[j] = 0.0f;
        __syncthreads();
    }
    // 4) top_k filter (mark selected as -p-1).
    if (d.top_k > 0 && d.top_k < d.n_vocab) {
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < d.top_k; ++k) {
                int best = -1;
                float bv = -3.402823466e+38F;
                for (int j = 0; j < d.n_vocab; ++j) {
                    if (s[j] >= 0.0f && s[j] > bv) {
                        bv = s[j];
                        best = j;
                    }
                }
                if (best < 0 || bv <= 0.0f) break;
                s[best] = -s[best] - 1.0f;
            }
        }
        __syncthreads();
        for (int j = tid; j < d.n_vocab; j += blockDim.x)
            s[j] = s[j] < 0.0f ? (-s[j] - 1.0f) : 0.0f;
        __syncthreads();
    }
    // 5) top_p filter (nucleus; mark then restore).
    if (d.top_p > 0.0f && d.top_p < 1.0f) {
        __syncthreads();
        if (tid == 0) {
            float cum = 0.0f;
            while (cum < d.top_p) {
                int best = -1;
                float bv = 0.0f;
                for (int j = 0; j < d.n_vocab; ++j) {
                    if (s[j] >= 0.0f && s[j] > bv) {
                        bv = s[j];
                        best = j;
                    }
                }
                if (best < 0 || bv <= 0.0f) break;
                s[best] = -s[best] - 1.0f;
                cum += bv;
            }
        }
        __syncthreads();
        for (int j = tid; j < d.n_vocab; j += blockDim.x)
            s[j] = s[j] < 0.0f ? (-s[j] - 1.0f) : 0.0f;
        __syncthreads();
    }
    // 6) renormalize.
    float fsum = 0.0f;
    for (int j = tid; j < d.n_vocab; j += blockDim.x) fsum += s[j];
    red[tid] = fsum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (tid < k) red[tid] += red[tid + k];
        __syncthreads();
    }
    const float inv_f = red[0] > 0.0f ? 1.0f / red[0] : 0.0f;
    for (int j = tid; j < d.n_vocab; j += blockDim.x) s[j] *= inv_f;
    __syncthreads();

    if (tid == 0) {
        if (d.top_ids != nullptr && d.n_top > 0) {
            int* out = d.top_ids + static_cast<int64_t>(row) * d.n_top;
            for (int k = 0; k < d.n_top; ++k) {
                int best = -1;
                float bv = -1.0f;
                for (int j = 0; j < d.n_vocab; ++j) {
                    if (s[j] > bv) {
                        bv = s[j];
                        best = j;
                    }
                }
                out[k] = best < 0 ? 0 : best;
                if (best >= 0) {
                    bool dup = false;
                    for (int q = 0; q < k; ++q)
                        if (out[q] == best) dup = true;
                    if (dup) {
                        // find next-best not already selected
                        bv = -1.0f;
                        best = -1;
                        for (int j = 0; j < d.n_vocab; ++j) {
                            bool used = false;
                            for (int q = 0; q < k; ++q)
                                if (out[q] == j) used = true;
                            if (!used && s[j] > bv) {
                                bv = s[j];
                                best = j;
                            }
                        }
                        out[k] = best < 0 ? 0 : best;
                    }
                }
            }
        }
        const uint64_t seed = d.row_seeds != nullptr ? d.row_seeds[row] : d.seed;
        const uint64_t counter = d.row_counters != nullptr ? d.row_counters[row] : 0;
        const uint64_t bits = splitmix64(seed ^ (counter * 0x9e3779b97f4a7c15ULL));
        const float u = static_cast<float>((bits >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        float cum = 0.0f;
        int chosen = 0;
        for (int j = 0; j < d.n_vocab; ++j) {
            if (s[j] <= 0.0f) continue;
            cum += s[j];
            chosen = j;
            if (u < cum) break;
        }
        d.tokens[row] = chosen;
    }
}

}  // namespace

Result launch_sample(void* stream, const SampleKernelArgs& a) {
    if (a.logits == nullptr || a.tokens == nullptr || a.n_vocab <= 0 || a.rows <= 0) {
        return error("turing sample: invalid args");
    }
    if (a.n_top < 0) return error("turing sample: negative n_top");
    const bool greedy_mode = a.greedy || a.temperature <= 0.0f;
    const bool history_penalty =
        a.history != nullptr && a.repetition_penalty != 1.0f && a.history_len > 0;
    const bool need_scratch =
        !greedy_mode || a.top_ids != nullptr || a.n_top > 0 || history_penalty || a.top_k > 0 || a.top_p < 1.0f ||
        a.min_p > 0.0f;
    if (need_scratch && a.scratch == nullptr) {
        return error("turing sample: scratch (rows*n_vocab floats) is required for this sampler configuration");
    }
    SampleDev d{};
    d.logits = a.logits;
    d.n_vocab = a.n_vocab;
    d.rows = a.rows;
    d.greedy = greedy_mode;
    d.top_k = a.top_k;
    d.top_p = a.top_p;
    d.min_p = a.min_p;
    d.temperature = a.temperature;
    d.repetition_penalty = a.repetition_penalty;
    d.penalty_last_n = a.penalty_last_n;
    d.seed = a.seed;
    d.logit_bias = a.logit_bias;
    d.allow_mask = a.allow_mask;
    d.tokens = a.tokens;
    d.history = a.history;
    d.history_len = a.history_len;
    d.row_seeds = a.row_seeds;
    d.row_counters = a.row_counters;
    d.top_ids = a.top_ids;
    d.n_top = a.n_top;
    d.scratch = a.scratch;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!need_scratch) {
        sample_greedy_kernel<<<static_cast<unsigned>(a.rows), 128, 0, s>>>(d);
    } else {
        sample_general_kernel<<<static_cast<unsigned>(a.rows), 256, 0, s>>>(d);
    }
    return check_launch(stream, "sample");
}

}  // namespace basalt::backend::arch::turing
