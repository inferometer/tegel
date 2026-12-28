// src/oldgpu/top_logits.hpp - the highest values of a few rows of logits, for a draw on the host that needs no others.
#pragma once

#include "model/host_sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::oldgpu {

struct TopLogit {
    float value = 0.0f;
    int32_t index = 0;
};

inline constexpr int kMostTop = 512;            ///< the highest `n`
inline constexpr int kTopCols = 64 * 4096;      ///< the longest row
inline constexpr int kTopScratch = 4096;        ///< floats of scratch a row takes
inline constexpr int kTopHead = 2;              ///< entries of a row's list before its values
/// All of its entries.
inline constexpr int top_room(int n) { return kTopHead + 2 * n + 64; }
/// The longest list worth asking for in a row of `cols` values, 0 for a row that is too long: with more, the bound the
/// kernels find lies so low that the list is cut short.
inline constexpr int most_top(int cols) {
    return cols > kTopCols ? 0 : std::min(kMostTop, cols / 4096 * 32 + std::min(32, cols % 4096 / 8));
}

/// The `n` highest values of each row of x [rows][cols] and any equal to the lowest of them, with a few more, in no order:
/// list[r * top_room(n)] has the lowest of them and their number, which says that the list is cut short where the room does
/// not hold them.  The entry after it is a double: with a `temperature` above 0 the row's sum of exp((value - lowest) /
/// temperature).  x, `list` and `scratch` are on the card.
cudaError_t top_logits(const float* x, int rows, int cols, int n, float temperature, TopLogit* list, float* scratch, cudaStream_t stream);
/// Of these lists only the lowest value, one as high as the row's `n`-th highest or a little lower.
cudaError_t top_cut(const float* x, int rows, int cols, int n, TopLogit* list, float* scratch, cudaStream_t stream);

/// The buffers of one row's list on its way from a card, for up to kMostTop.
struct RowList {
    float* scratch = nullptr;     ///< [kTopScratch], on the card
    TopLogit* card = nullptr;     ///< [top_room(kMostTop)]
    TopLogit* host = nullptr;     ///< the same in page-locked memory
    cudaError_t queue(const float* logits, int cols, int n, float temperature, cudaStream_t stream) const {
        const cudaError_t e = top_logits(logits, 1, cols, n, temperature, card, scratch, stream);
        return e != cudaSuccess ? e : cudaMemcpyAsync(host, card, static_cast<size_t>(top_room(n)) * sizeof(TopLogit), cudaMemcpyDeviceToHost, stream);
    }
};

/// Joins a row's list, on the host now, to those in `out` of the shares before; its first value is token `from`'s.  False
/// when it was cut short.
inline bool add_listed(const TopLogit* list, int n, int32_t from, model::ShortList& out) {
    if (list->index < 1 || list->index > top_room(n) - kTopHead) return false;
    std::vector<TopLogit> all(list + kTopHead, list + kTopHead + list->index);
    std::sort(all.begin(), all.end(), [](const TopLogit& a, const TopLogit& b) { return a.index < b.index; });
    model::ShortList share;
    share.sums.push_back({std::bit_cast<double>(list[1]), list->value});
    for (const TopLogit& t : all) {
        share.ids.push_back(from + t.index);
        share.logits.push_back(t.value);
    }
    model::join_share(out, share);
    return true;
}

}  // namespace basalt::oldgpu
