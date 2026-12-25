// src/models/qwen4exp/oldgpu_history.cu - which blocks a call lacks, their places on the card and their way there.
#include "models/qwen4exp/oldgpu_history.hpp"

#include "backend/common/weight_memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::qwen4exp::oldgpu {
namespace {

using backend_ext::kQsaStepCount;
using backend_ext::kQsaStepWidth;
using backend_ext::QsaKvMode;
using backend_ext::QsaKvPools;

constexpr int kState = 4;               // a layer's counters: blocks missed by this call, those with a place now, the hand, all fetched
constexpr int kAbsent = -1, kAwaited = -2;   // place_of: not on the card; missed by this call
constexpr int kThreads = 256;

struct Want {
    const int32_t *ids, *steps;
    int32_t *place_of, *used, *missed, *state;
    int cap, page, places, call;
};

/// The block that thread's cell j opens in its row, or -1.
__device__ __forceinline__ int opened(const int32_t* ids, int j, int n, int page) {
    if (j >= n || ids[j] < 0) return -1;
    const int b = ids[j] / page;
    return j > 0 && ids[j - 1] / page == b ? -1 : b;
}

/// Marks the wanted blocks that are on the card as used by this call and lists the others once each.
__global__ void want_kernel(Want a) {
    const int row = blockIdx.y, n = min(a.steps[row * kQsaStepCount + kQsaStepWidth], a.cap);
    const int b = opened(a.ids + static_cast<int64_t>(row) * a.cap, blockIdx.x * kThreads + threadIdx.x, n, a.page);
    if (b < 0) return;
    const int place = a.place_of[b];
    if (place >= 0) {
        a.used[place] = a.call;
    } else if (place == kAbsent && atomicCAS(&a.place_of[b], kAbsent, kAwaited) == kAbsent) {
        const int i = atomicAdd(&a.state[0], 1);
        if (i >= a.places) __trap();   // fetch() lets no more through
        a.missed[i] = b;
    }
}

/// Gives every missed block a place, from the hand on: one that no late call used, else one that this call does not.
__global__ void place_kernel(Want a, int32_t* block_in) {
    __shared__ int32_t given;
    const int tid = threadIdx.x, n = a.state[0], hand = a.state[2], turns = (a.places + kThreads - 1) / kThreads;
    if (tid == 0) given = 0;
    __syncthreads();
    int done = 0, turn = 0;
    for (int late = 16; late >= 0; late -= late > 4 ? 12 : 4) {
        for (int i = 0; i < turns && done < n; ++i, ++turn) {
            const int at = (hand + i) % turns * kThreads + tid;
            if (at < a.places && a.used[at] < a.call - late) {
                const int k = atomicAdd(&given, 1);
                if (k < n) {
                    const int old = block_in[at], b = a.missed[k];
                    if (old >= 0) a.place_of[old] = kAbsent;
                    block_in[at] = b;
                    a.place_of[b] = at;
                    a.used[at] = a.call;
                }
            }
            __syncthreads();
            done = given;
            __syncthreads();
        }
    }
    if (tid != 0) return;
    if (done < n) __trap();
    a.state[0] = 0;
    a.state[1] = n;
    a.state[2] = (hand + max(turn - 1, 0)) % turns;
    a.state[3] += n;
}

struct Fill {
    const uint8_t* from[4];
    uint8_t* to[4];
    int bytes[4];   ///< of a block in this plane
    const int32_t *place_of, *missed, *state;
};

/// Every missed block's bytes from the history to its place.
__global__ void fill_kernel(Fill a) {
    const int n = a.state[1];
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int b = a.missed[i], place = a.place_of[b];
        for (int p = 0; p < 4; ++p) {
            const uint4* from = reinterpret_cast<const uint4*>(a.from[p] + static_cast<int64_t>(b) * a.bytes[p]);
            uint4* to = reinterpret_cast<uint4*>(a.to[p] + static_cast<int64_t>(place) * a.bytes[p]);
            for (int v = threadIdx.x; v < a.bytes[p] / 16; v += blockDim.x) to[v] = from[v];
        }
    }
}

/// The first group of eight rows that wants each block, and how many blocks each group is the first to want.
__global__ void first_kernel(const int32_t* ids, const int32_t* steps, int cap, int page, int together, int32_t* first, int32_t* counts) {
    const int row = blockIdx.y, n = min(steps[row * kQsaStepCount + kQsaStepWidth], cap), group = row / together;
    const int b = opened(ids + static_cast<int64_t>(row) * cap, blockIdx.x * kThreads + threadIdx.x, n, page);
    if (b < 0 || first[b] <= group) return;
    const int before = atomicMin(&first[b], group);
    if (before <= group) return;
    atomicAdd(&counts[group], 1);
    if (before < gridDim.y) atomicSub(&counts[before], 1);
}

/// The planes of pools as bytes, and the bytes a block has in each.
void planes(const QsaKvPools& p, const backend_ext::QsaShape& s, uint8_t* (&at)[4], int (&bytes)[4]) {
    const int rows = static_cast<int>(s.n_head_kv * s.page_size), dim = static_cast<int>(s.head_dim);
    const auto set = [&](int i, void* q, int row) {
        at[i] = static_cast<uint8_t*>(q);
        bytes[i] = q == nullptr ? 0 : rows * row;
    };
    const bool half = p.mode == QsaKvMode::F16;
    set(0, half ? static_cast<void*>(p.k_pool) : p.k_q, half ? 2 * dim : dim);
    set(1, half ? static_cast<void*>(p.v_pool) : p.v_q, half ? 2 * dim : dim);
    set(2, half ? nullptr : p.k_scale, dim / 64 * 2);
    set(3, half ? nullptr : p.v_scale, dim / 64 * 2);
}

/// Pools of `blocks` blocks at `at`.
QsaKvPools pools_at(uint8_t* at, const backend_ext::QsaShape& s, QsaKvMode mode, int64_t blocks, const int32_t* table) {
    const int64_t values = blocks * s.n_head_kv * s.page_size * s.head_dim;
    QsaKvPools p;
    p.mode = mode;
    p.page_table = table;
    if (mode == QsaKvMode::F16) {
        p.k_pool = reinterpret_cast<uint16_t*>(at);
        p.v_pool = p.k_pool + values;
    } else {
        p.k_q = reinterpret_cast<int8_t*>(at);
        p.v_q = p.k_q + values;
        p.k_scale = reinterpret_cast<uint16_t*>(at + 2 * values);
        p.v_scale = p.k_scale + values / 64;
    }
    return p;
}

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) err = std::string("the attention history: ") + what + ": " + cudaGetErrorString(e);
    return e == cudaSuccess;
}

}  // namespace

uint64_t History::bytes(const backend_ext::QsaShape& s, QsaKvMode mode, int64_t cells) {
    const uint64_t values = static_cast<uint64_t>((cells + s.page_size - 1) / s.page_size * s.page_size * s.n_head_kv * s.head_dim);
    return mode == QsaKvMode::F16 ? 4 * values : 2 * values + values / 64 * 4;
}

bool History::take_ram(uint64_t bytes, std::string& err, HostAlloc alloc) {
    close();
    void* ram = nullptr;
    if (!good(alloc(&ram, bytes, cudaHostAllocDefault), "its page-locked RAM", err)) return false;
    ram_ = static_cast<uint8_t*>(ram);
    ram_bytes_ = bytes;
    return true;
}

bool History::open(const Shape& s, const int32_t* in_order, cudaStream_t stream, std::string& err) {
    s_ = s;
    stream_ = stream;
    blocks_ = (s.cells + s.qsa.page_size - 1) / s.qsa.page_size;
    if (s.places < least_places(s.qsa, s.cap)) return err = "the attention history needs room for " + std::to_string(least_places(s.qsa, s.cap)) + " blocks a layer on the card", false;
    const uint64_t layer_ram = bytes(s.qsa, s.mode, s.cells), layer_card = bytes(s.qsa, s.mode, s.places * s.qsa.page_size);
    if (const uint64_t ram = layer_ram * static_cast<uint64_t>(s.layers); (ram_ == nullptr || ram_bytes_ != ram) && !take_ram(ram, err)) return false;
    max_groups_ = 65535 / kTogether + 1;
    const int64_t a_layer = blocks_ + 2 * s.places + kState, shared = s.places + blocks_ + max_groups_;
    table_bytes_ = static_cast<uint64_t>(s.layers * a_layer + shared) * 4;
    card_bytes_ = layer_card * static_cast<uint64_t>(s.layers) + table_bytes_;
    auto& memory = backend::WeightMemory::instance();
    void *card = nullptr, *tables = nullptr, *counts = nullptr;
    const bool ok = good(cudaHostAlloc(&counts, static_cast<size_t>(max_groups_) * 4, cudaHostAllocDefault), "its page-locked RAM", err) &&
                    good(memory.alloc(&card, layer_card * static_cast<uint64_t>(s.layers)), "its blocks on the card", err) &&
                    good(memory.alloc(&tables, table_bytes_), "its tables on the card", err);
    vram_ = static_cast<uint8_t*>(card);
    tables_ = static_cast<int32_t*>(tables);
    h_counts_ = static_cast<int32_t*>(counts);
    if (!ok) {
        close();
        return false;
    }
    layers_.resize(static_cast<size_t>(s.layers));
    int32_t* t = tables_;
    for (int i = 0; i < s.layers; ++i) {
        Layer& l = layers_[static_cast<size_t>(i)];
        l.place_of = t;
        l.block_in = l.place_of + blocks_;
        l.used = l.block_in + s.places;
        l.state = l.used + s.places;
        t += a_layer;
        l.history = pools_at(ram_ + layer_ram * static_cast<uint64_t>(i), s.qsa, s.mode, blocks_, in_order);
        l.card = pools_at(vram_ + layer_card * static_cast<uint64_t>(i), s.qsa, s.mode, s.places, l.place_of);
    }
    missed_ = t;
    first_ = missed_ + s.places;
    counts_ = first_ + blocks_;
    return forget(err);
}

void History::close() {
    auto& memory = backend::WeightMemory::instance();
    if (vram_ != nullptr) memory.free(vram_);
    if (tables_ != nullptr) memory.free(tables_);
    if (ram_ != nullptr) (void) cudaFreeHost(ram_);
    if (h_counts_ != nullptr) (void) cudaFreeHost(h_counts_);
    vram_ = ram_ = nullptr;
    tables_ = h_counts_ = nullptr;
    ram_bytes_ = 0;
    layers_.clear();
}

bool History::forget(std::string& err) {
    for (Layer& l : layers_) {
        // no block has a place, no place a block, and every place was last used long ago
        l.calls = 32;
        if (!good(cudaMemsetAsync(l.place_of, 0xff, static_cast<size_t>(blocks_ + s_.places) * 4, stream_), "its tables", err) ||
            !good(cudaMemsetAsync(l.used, 0, static_cast<size_t>(s_.places + kState) * 4, stream_), "its tables", err))
            return false;
    }
    return true;
}

bool History::fetch(int layer, const int32_t* ids, const int32_t* steps, int64_t cells, int from, int rows, int& to, std::string& err) {
    Layer& l = layers_[static_cast<size_t>(layer)];
    const int page = static_cast<int>(s_.qsa.page_size), cap = static_cast<int>(s_.cap), left = rows - from;
    const int64_t a_row = blocks_a_row(s_.qsa, s_.cap);
    const unsigned across = static_cast<unsigned>((cap + kThreads - 1) / kThreads);
    ids += static_cast<int64_t>(from) * cap;
    steps += static_cast<int64_t>(from) * kQsaStepCount;
    int64_t wanted = std::min<int64_t>(left * a_row, cells / page + 1);
    to = rows;
    if (wanted > s_.places) {
        const int groups = (left + kTogether - 1) / kTogether;
        if (!good(cudaMemsetAsync(first_, 0x7f, static_cast<size_t>(blocks_) * 4, stream_), "its tables", err) ||
            !good(cudaMemsetAsync(counts_, 0, static_cast<size_t>(groups) * 4, stream_), "its tables", err))
            return false;
        first_kernel<<<dim3(across, static_cast<unsigned>(left)), kThreads, 0, stream_>>>(ids, steps, cap, page, kTogether, first_, counts_);
        if (!good(cudaGetLastError(), "counting a prompt's blocks", err) ||
            !good(cudaMemcpyAsync(h_counts_, counts_, static_cast<size_t>(groups) * 4, cudaMemcpyDeviceToHost, stream_), "counting a prompt's blocks", err) ||
            !good(cudaStreamSynchronize(stream_), "counting a prompt's blocks", err))
            return false;
        int g = 0;
        for (wanted = 0; g < groups && wanted + h_counts_[g] <= s_.places; ++g) wanted += h_counts_[g];
        to = std::min(rows, from + g * kTogether);
        if (to == from) return err = "internal: eight rows want more blocks than the card holds", false;
    }
    ++l.calls;
    const Want w{ids, steps, l.place_of, l.used, missed_, l.state, cap, page, static_cast<int>(s_.places), l.calls};
    want_kernel<<<dim3(across, static_cast<unsigned>(to - from)), kThreads, 0, stream_>>>(w);
    place_kernel<<<1, kThreads, 0, stream_>>>(w, l.block_in);
    Fill f{};
    uint8_t* at[4];
    planes(l.history, s_.qsa, at, f.bytes);
    std::copy(at, at + 4, f.from);
    planes(l.card, s_.qsa, f.to, f.bytes);
    f.place_of = l.place_of, f.missed = missed_, f.state = l.state;
    fill_kernel<<<static_cast<unsigned>(std::min<int64_t>(wanted, 512)), 128, 0, stream_>>>(f);
    return good(cudaGetLastError(), "fetching blocks", err);
}

int64_t History::fetched() {
    int64_t n = 0;
    for (Layer& l : layers_) {
        int32_t s = 0;
        if (cudaMemcpyAsync(&s, l.state + 3, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess) return -1;
        n += s;
        (void) cudaMemsetAsync(l.state + 3, 0, 4, stream_);
    }
    return n;
}

}  // namespace basalt::models::qwen4exp::oldgpu
