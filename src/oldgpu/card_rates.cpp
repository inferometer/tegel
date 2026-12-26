// src/oldgpu/card_rates.cpp - see card_rates.hpp.
#include "oldgpu/card_rates.hpp"

#include "oldgpu/dense.hpp"

#include <string>

namespace basalt::oldgpu {

double link_rate(cudaStream_t s) {
    constexpr size_t kBytes = size_t{32} << 20;
    constexpr int kRounds = 6;
    void *h = nullptr, *d = nullptr;
    double best = 0.0;
    if (cudaHostAlloc(&h, kBytes, cudaHostAllocWriteCombined) == cudaSuccess && cudaMalloc(&d, kBytes) == cudaSuccess)
        best = best_rate(s, static_cast<double>(kBytes), kRounds, [&] { return cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, s) == cudaSuccess; });
    if (d != nullptr) (void) cudaFree(d);
    if (h != nullptr) (void) cudaFreeHost(h);
    return best;
}

double product_rate(cudaStream_t s, int type, const uint8_t* host, int n_out, int n_in, bool cores, bool half_cores, double warm) {
    constexpr int kRounds = 12, kTimes = 8;
    const int rows = Dense::kPiece;
    const size_t bytes = matrix_bytes(type, n_out, n_in), tail = matrix_tail(type, n_in);
    if (bytes == 0) return 0.0;
    const size_t weights = (bytes + tail + 255) / 256 * 256, x = static_cast<size_t>(rows) * static_cast<size_t>(n_in) * sizeof(float);
    Dense::Room room;
    room.rows = rows, room.half_cores = half_cores;
    room.need(type, n_in);
    Dense dense;
    std::string err;
    uint8_t* d = nullptr;
    if (!dense.open(room, err) || cudaMalloc(reinterpret_cast<void**>(&d), weights + x + static_cast<size_t>(rows) * static_cast<size_t>(n_out) * sizeof(float)) != cudaSuccess) return 0.0;
    Matrix m;
    m.type = type, m.w = d, m.n_out = n_out, m.n_in = n_in, m.tail = tail;
    const auto* in = reinterpret_cast<const float*>(d + weights);
    auto* out = reinterpret_cast<float*>(d + weights + x);
    double best = 0.0;
    if (find_top(host, m) && cudaMemsetAsync(d, 0, weights + x, s) == cudaSuccess && cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess &&
        cudaStreamSynchronize(s) == cudaSuccess) {
        dense.load(m);
        const auto group = [&] {
            for (int i = 0; i < kTimes; ++i)
                if (!dense.run(s, m, in, out, rows, cores, err)) return false;
            return true;
        };
        bool ok = true;
        for (const auto t0 = std::chrono::steady_clock::now(); ok && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < warm;)
            ok = group() && cudaStreamSynchronize(s) == cudaSuccess;
        if (ok) best = best_rate(s, static_cast<double>(kTimes) * rows * n_out * n_in, kRounds, group);
    }
    (void) cudaFree(d);
    return best;
}

}  // namespace basalt::oldgpu
