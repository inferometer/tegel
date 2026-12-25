// src/models/inkling2/oldgpu/kernels.hpp - Inkling 2's own steps in FP32, for cards without FP8 tensor cores. Device
// pointers, rows one after the other; a call enqueues on the stream. Except for attend's prompt path a row has the same
// bits in any call, however the rows divide into calls. They throw std::runtime_error when a launch fails.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2::oldgpu {

constexpr int kHeadDim = 128;
constexpr int kPerGroup = 3;      ///< query heads that share a key/value head
constexpr int kTaps = 4;          ///< of a short convolution
constexpr int kMaxStates = 8;     ///< a depth mix takes at most

/// A cached row's INT8 codes and one FP16 scale for 32 of them.
struct Kvq8 {
    const int8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
};
/// The relative bias: r [rows][n_head][n_rel] over the learned table [extent][n_rel]; none at a distance of extent or more.
struct RelBias {
    const float* r = nullptr;
    const float* table = nullptr;
    int n_rel = 16, extent = 1024;
};
/// One layer application's cache: FP16 keys and values [cells][kv_heads][128], or INT8 (kq, vq).
struct Attend {
    const uint16_t *k = nullptr, *v = nullptr;
    Kvq8 kq, vq;
    int n_head = 0, kv_heads = 0;
    int window = 0;               ///< positions a row attends, its own among them; 0: every one
    int ring = 0;                 ///< cells, position p in p % ring; 0: position p in cell p
};
/// Floats of attend's scratch for `rows` decoded rows.
size_t attend_work_floats(int rows, int n_head);
/// out [rows][n_head][128]: softmax(q . k / sqrt(128) + bias) v, with one more logit `sinks` [rows][n_head] that weighs no
/// value, times sigmoid(gate). The rows are at positions pos .. and their keys are in the cache.
/// `prompt`: on the FP16 tensor cores of a card that has them, else in larger blocks; other rounding than a decoded row's.
void attend(const Attend& c, const float* q, const RelBias& rel, const float* sinks, const float* gate, int64_t pos, int rows,
            float* out, float* work, bool prompt, cudaStream_t st);
/// x *= sigmoid(gate), n values.
void gate_rows(float* x, const float* gate, int64_t n, cudaStream_t st);

/// y = x / rms(x) * w over rows of n values.
void norm_rows(const float* x, const float* w, int rows, int n, float eps, float* y, cudaStream_t st);

/// y = v * min(1, limit / (|v| + 1e-6)) * tau(position), v = x * scale, over heads of `dim` values. tau is 1 with floor 0,
/// else 1 + alpha * log(max(1, (p + 1) / floor)).
struct Clip {
    const float* scale = nullptr;
    int dim = 0, heads = 0;
    float limit = 0.f, alpha = 0.f, floor = 0.f;
};
void clip_rows(const float* x, const Clip& c, int64_t pos, int rows, float* y, cudaStream_t st);

/// The keys (clipped to `limit`) and the values (rms 1) of rows from position `pos`, after their short convolutions, into
/// the cache. taps [rows][kv_heads][4]: input-dependent taps, or null. state: the last three inputs of a channel.
struct KvStore {
    const float *k = nullptr, *v = nullptr;              ///< [rows][kv_heads * 128]
    const float *k_conv = nullptr, *v_conv = nullptr;    ///< [channels][4]
    const float *k_taps = nullptr, *v_taps = nullptr;
    float *k_state = nullptr, *v_state = nullptr;        ///< [channels][3], moved past the rows
    float limit = 0.f, eps = 0.f;
};
void store_kv(const KvStore& s, const Attend& to, int64_t pos, int rows, cudaStream_t st);

/// The short convolution of rows x [rows][n] with its residual; added to `out`, or written there (`fresh`).
void conv_rows(const float* x, const float* w, float* state, int rows, int n, bool fresh, float* out, cudaStream_t st);

/// out[q] = sum_k softmax_k(s_k . query[q] / sqrt(n)) s_k over the states scaled to rms 1. n a multiple of 4, at most 3072.
struct Mix {
    const float* state[kMaxStates] = {};
    int n_state = 0;
    const float* query = nullptr;                        ///< [n_query][n]
    int n_query = 1;
    float* out[4] = {};
};
void mix_rows(const Mix& m, int rows, int n, float eps, cudaStream_t st);

/// A looped layer's controller: r = down [rms(cur), rms(msg)], out = (1 - tanh(forget r)) cur + tanh(gain r) msg.
struct Control {
    const float *cur = nullptr, *msg = nullptr;
    const float *down = nullptr, *gain = nullptr, *forget = nullptr;   ///< [rank][2n], [n][rank], [n][rank]
    float* out = nullptr;
};
/// Up to four at once. work: count * rows * rank floats; rank at most 64.
void control_rows(const Control* c, int count, int rows, int n, int rank, float eps, float* work, cudaStream_t st);

/// y [rows][n_out] = x [rows][n_in] W^T in FP32.
void f32_rows(const float* w, const float* x, float* y, int n_in, int n_out, int rows, cudaStream_t st);

/// out[r] = sum_j w[r][j] pair[r * k + j] over rows of n values, slot by slot; a pair lies on the card (e) or, where off is
/// set, in mapped host memory (host), at the same index.
void combine_rows(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k, int n, float* out, cudaStream_t st);

/// x = cap * tanh(x / cap), n values.
void softcap(float* x, float cap, int64_t n, cudaStream_t st);

}  // namespace basalt::models::inkling2::oldgpu
