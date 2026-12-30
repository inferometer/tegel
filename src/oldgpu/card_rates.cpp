// src/oldgpu/card_rates.cpp - see card_rates.hpp.
#include "oldgpu/card_rates.hpp"

#include "oldgpu/dense.hpp"

#include <exception>
#include <iterator>
#include <string>
#include <vector>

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
        if (warm_up(s, warm, group)) best = best_rate(s, static_cast<double>(kTimes) * rows * n_out * n_in, kRounds, group);
    }
    (void) cudaFree(d);
    return best;
}

double attention_rate(cudaStream_t s, const mla::Shape& shape, int cells, int rows, bool cores) try {
    constexpr int kRounds = 8, kTimes = 8;
    const size_t R = static_cast<size_t>(rows), H = static_cast<size_t>(shape.heads), W = static_cast<size_t>(shape.rank + shape.rot);
    const auto up = [](size_t n) { return (n + 255) / 256 * 256; };
    // the cells, the rows' queries, the sinks, each row's first cell and count, the scratch, the sums
    const size_t at[] = {up(static_cast<size_t>(cells) * mla::row_bytes(mla::Row::fp16, shape.rank, shape.rot)), up(R * H * W * 4), up(H * 4), up(R * 4), up(R * 4),
                         up(mla::attend_work_bytes(shape.heads, cells, rows)), up(R * H * static_cast<size_t>(shape.rank) * 4)};
    size_t all = 0;
    for (const size_t n : at) all += n;
    uint8_t* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), all) != cudaSuccess) return 0.0;
    uint8_t* p[std::size(at)];
    for (size_t i = 0, to = 0; i < std::size(at); to += at[i++]) p[i] = d + to;
    double best = 0.0;
    try {
        const std::vector<int32_t> count(R, cells);
        mla::Cache c;
        c.rows = p[0];
        const mla::Cells k{reinterpret_cast<const int32_t*>(p[3]), reinterpret_cast<const int32_t*>(p[4]), nullptr, 0};
        const auto group = [&] {
            for (int i = 0; i < kTimes; ++i)
                (cores && mla::attend_cores_ok(c) ? mla::attend_cores : mla::attend)(shape, c, reinterpret_cast<const float*>(p[1]), k, reinterpret_cast<const float*>(p[2]), rows, cells, p[5],
                                                                                    reinterpret_cast<float*>(p[6]), s);
            return true;
        };
        if (cudaMemsetAsync(d, 0, all, s) == cudaSuccess && cudaMemcpyAsync(p[4], count.data(), R * 4, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess)
            best = best_rate(s, static_cast<double>(kTimes) * rows, kRounds, group);
    } catch (const std::exception&) {}   // a card that cannot run it has no rate
    (void) cudaFree(d);
    return best;
} catch (const std::exception&) {
    return 0.0;
}

}  // namespace basalt::oldgpu
