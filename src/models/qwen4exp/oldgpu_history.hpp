// src/models/qwen4exp/oldgpu_history.hpp - a card's K/V with the whole history in page-locked RAM: the card holds the
// blocks of cells attended to lately and fetches the others just before the attention that selected them.
//
// Every layer has two sets of pools over the same blocks (pages) of cells: `history` with all of them in their order, in
// host memory the card can address, and `card` with `places` of them. New cells go to both; a block the card gives up is
// only forgotten. The attention runs on `card` as it does on a cache that is all in VRAM, so its output has the same bits.
// A long prompt goes through a layer in pieces that together attend to most of the history. For those the room of all
// layers' places serves the one layer that runs, so that its blocks come once and not once a piece.
// The idea and the numbers behind the default size are PolyStrata's (--kv-block-cache, MIT, see THIRD_PARTY_LICENSES).
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {

class History {
public:
    struct Shape {
        backend_ext::QsaShape qsa;
        backend_ext::QsaKvMode mode = backend_ext::QsaKvMode::F16;
        int64_t cells = 0;    ///< the context
        int64_t cap = 0;      ///< cells a row selects at most
        int64_t places = 0;   ///< blocks a layer holds on the card
        int layers = 0;
    };
    History() = default;
    ~History() { close(); }
    History(const History&) = delete;
    History& operator=(const History&) = delete;

    /// The bytes of a layer's K/V over `cells` cells, a whole number of blocks.
    static uint64_t bytes(const backend_ext::QsaShape& s, backend_ext::QsaKvMode mode, int64_t cells);
    /// Places that serve every call: eight rows of a prompt, which are attended to together, may share no block.
    static int64_t least_places(const backend_ext::QsaShape& s, int64_t cap) { return kTogether * blocks_a_row(s, cap); }

    /// Page-locks the RAM of all layers, which open() then uses; `alloc` as cudaHostAlloc. Nothing is held after a refusal.
    using HostAlloc = cudaError_t (*)(void**, size_t, unsigned);
    bool take_ram(uint64_t bytes, std::string& err, HostAlloc alloc = cudaHostAlloc);
    bool open(const Shape& s, const int32_t* in_order, cudaStream_t stream, std::string& err);
    void close();
    bool on() const { return !layers_.empty(); }
    /// Where the last fetch() for the layer put its blocks.
    const backend_ext::QsaKvPools& card(int layer) const { return layer == owner_ ? all_.card : layers_[static_cast<size_t>(layer)].card; }
    const backend_ext::QsaKvPools& history(int layer) const { return layers_[static_cast<size_t>(layer)].history; }
    /// Whether `p` lies in the history's host memory.
    bool in_ram(const void* p) const {
        const auto* b = static_cast<const uint8_t*>(p);
        return ram_ != nullptr && b >= ram_ && b < ram_ + ram_bytes_;
    }
    uint64_t ram_bytes() const { return ram_bytes_; }
    uint64_t card_bytes() const { return card_bytes_; }

    /// Puts the blocks that the rows from `from` on select (ids [rows][cap], ascending; steps as the attention takes them) on
    /// the card, for as many rows as have room: [from, to), all of them or a multiple of eight. `cells`: the context with
    /// these rows. `in_pieces`: the layer gets more rows before another layer's turn, and all layers' room until then.
    /// Waits for the stream when the blocks might not all fit, else only queues work.
    bool fetch(int layer, const int32_t* ids, const int32_t* steps, int64_t cells, int from, int rows, bool in_pieces, int& to, std::string& err);
    /// The history was written over: the card's blocks no longer hold it.
    bool forget(std::string& err);
    /// Blocks fetched since the last call; waits for the stream.
    int64_t fetched();

private:
    static constexpr int kTogether = 8;
    static int64_t blocks_a_row(const backend_ext::QsaShape& s, int64_t cap) { return cap / s.page_size + 2; }
    struct Layer {
        backend_ext::QsaKvPools history, card;
        int32_t *place_of = nullptr, *block_in = nullptr, *used = nullptr, *state = nullptr;
        int64_t places = 0;
        int32_t calls = 0;
    };
    bool empty(Layer& l, std::string& err);
    Shape s_;
    cudaStream_t stream_ = nullptr;
    std::vector<Layer> layers_;
    Layer all_;                          ///< the places of all layers as one layer's, `owner_`'s; -1: each layer has its own
    int owner_ = -1;
    int64_t blocks_ = 0;
    uint8_t *ram_ = nullptr, *vram_ = nullptr;
    uint64_t ram_bytes_ = 0, card_bytes_ = 0;
    int32_t *tables_ = nullptr;          ///< the layers' tables, then the two below
    uint64_t table_bytes_ = 0;
    int32_t *missed_ = nullptr;          ///< the blocks a call lacks
    int32_t *first_ = nullptr, *counts_ = nullptr, *h_counts_ = nullptr;   ///< the first eight rows that want a block; new blocks of each eight
    int64_t max_groups_ = 0;
};

}  // namespace basalt::models::qwen4exp::oldgpu
