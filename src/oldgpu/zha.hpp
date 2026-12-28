// src/oldgpu/zha.hpp - attention over a long chat through an index: every key and value lies in RAM in 4 bits, the card holds
// the latest ones and a summary of every 64, and a row reads exactly the chunks its summaries rank best. The other chunks
// count as their summary, so the output differs from attention over every key: an option, never a default.
//
// The method and most of the arithmetic are adapted from PolyStrata pull request #336 by CrownedSilverFox, "Inkling 2's full
// layers through a ZHA index" (src/poly/inkling2_zha.cu and .hpp as of commit 8d510bf9e, MIT; see THIRD_PARTY_LICENSES),
// after ZHA, arXiv 2610.42112. Written new: the ordered choices, whose sums do not depend on when a thread ran, the
// tiles counted from position 0, the pool, the staging, the layouts and this interface. zha_*.cu name what each one took.
//
// A model gives fp16 keys and values, reference queries for the summaries, and its heads' queries. Nothing here waits for the
// card: positions are numbers the caller has.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::oldgpu::zha {

constexpr int kDim = 128;        ///< values of a head
constexpr int kChunk = 64;       ///< keys a summary stands for
constexpr int kRefs = 4;         ///< reference queries, each with a summary of its own of every chunk
constexpr int kRecent = 1024;    ///< keys before a row that it always reads exactly, whole chunks of them
/// Rows of a prompt that choose their chunks together, counted from position 0. One choice a row would bring far more chunks
/// over the link; more rows would share a choice that fits none of them.
constexpr int kTile = 64;
/// Query heads that share a key/value head and choose together: they read the same keys, so a chunk is fetched once.
constexpr int kPer = 3;
/// What a choice takes of the far chunks: so many, or all of them where there are fewer. The published method also stops at 16 % of
/// them; without that a short chat pays what a long one does and is closer to attention over every key.
constexpr int kMost = 256;
/// Chunks a key/value head keeps on the card for the tokens it writes, at least kMost + 1: the next token then fetches only
/// what the ones before did not read.
constexpr int kPool = 600;
/// A choice holds a score for every chunk in a block's shared memory, 48 KB on every card since Pascal.
constexpr int64_t kMaxContext = 524288;

struct Shape {
    int kv_heads = 0;            ///< with kPer query heads each
    int layers = 0;              ///< that have an index
    int64_t context = 0;
    int rows = 0;                ///< a call's at most
    int n_rel = 0, extent = 0;   ///< of the bias by distance, at most kRecent; 0: none
    bool cores = false;          ///< a prompt's products on FP16 tensor cores
    int chunks() const { return static_cast<int>((context + kChunk - 1) / kChunk + 31) / 32 * 32; }
    int tiles() const { return rows / kTile + 1; }
    int ring() const { return (rows + kRecent + 2 * kChunk - 1) / kChunk * kChunk; }
    int n_head() const { return kv_heads * kPer; }
};

/// Keys and values in 4 bits: (code - 8) * scale, a scale for 32 values. A head's row is 64 bytes of codes and 4 scales.
struct Rows4 {
    uint8_t *k = nullptr, *v = nullptr;
    uint16_t *kd = nullptr, *vd = nullptr;
};
/// In 8 bits: code * scale, 128 bytes and 4 scales; position p lies in cell p % cells.
struct Ring8 {
    int8_t *k = nullptr, *v = nullptr;
    uint16_t *kd = nullptr, *vd = nullptr;
    int cells = 0;
};
/// Summary r of chunk c for key/value head g is row (g * chunks + c) * kRefs + r, in 4 bits as Rows4's. `bias`: what the score
/// of its key lacks of the log of the summed weights of the chunk's keys.
struct Sums {
    Rows4 at;
    float* bias = nullptr;
};
/// The chunks kept for written tokens: head g's place p is row (g * kPool + p) * kChunk of `at`.
struct Pool {
    Rows4 at;
    int *owner = nullptr, *stamp = nullptr;   ///< [kv_heads][kPool]: the chunk in a place, the token that read it last
    int* map = nullptr;                       ///< [kv_heads][chunks]: a chunk's place, or -1
    int* hand = nullptr;                      ///< [kv_heads]: where the search for a place to reuse goes on
};

/// What a call reads and writes. q, sinks and out are [rows][heads](...), as the model's own attention has them.
struct Feed {
    const uint16_t *k = nullptr, *v = nullptr;   ///< fp16 [cells][kv_heads][kDim], position p in cell p % cells
    int cells = 0;
    const float* q = nullptr;
    const float *rel = nullptr, *table = nullptr;   ///< [rows][heads][n_rel], [extent][n_rel]; null: no bias
    const float* sinks = nullptr;                ///< one more logit that weighs no value; null: none
    float* out = nullptr;                        ///< [rows][heads][kDim]
    int64_t pos = 0;
    int rows = 0;
    bool prompt = false;                         ///< choices by tiles; else every row by itself, whatever the call's rows
    bool goes_on = false;                        ///< the layer's rows before these came in the call before
};

class Index {
public:
    /// What it takes: on the card for good, for one conversation's recent keys (ring()), in places lent for a long read, and in RAM.
    static uint64_t card_bytes(const Shape& s);
    static uint64_t ring_bytes(const Shape& s);     ///< of a layer
    static uint64_t staged_bytes(const Shape& s);
    static uint64_t ram_bytes(const Shape& s);
    /// Why the shape has no index; empty: it has one.
    static std::string refused(const Shape& s);

    Index() = default;
    ~Index();
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    /// `refs` [layers][kv_heads][kRefs][kDim] in host memory; zeros make every summary its chunk's plain mean.
    bool open(const Shape& s, const float* refs, int device, cudaStream_t stream, std::string& err);
    bool on() const { return !layers_.empty(); }
    /// Where a layer's recent keys lie: ring_bytes() of the memory that a saved conversation copies.
    void place_ring(int layer, uint8_t* at);
    /// staged_bytes() for the calls until the next one of these, or null for the index's own, which hold one head's chunks.
    void lend(uint8_t* at) { lent_ = at; }
    /// The host wrote rows of the layers' keys and values: the summaries are made again from them.
    void rows_written();
    /// The rows' keys and values join the index, then their attention. Throws std::runtime_error when a launch fails.
    void attend(int layer, const Feed& f);

    /// A layer's keys and values in RAM, one row a position, for a copy of the conversation.
    struct Part {
        uint8_t* at = nullptr;
        size_t row_bytes = 0;
    };
    static constexpr int kParts = 4;
    void parts(int layer, Part (&p)[kParts]) const;
    const Shape& shape() const { return s_; }

private:
    struct Layer {
        Rows4 rows;                ///< in page-locked RAM
        Ring8 ring;
        Sums sums;
        Pool pool;
        const float* refs = nullptr;
        int64_t next = 0;          ///< the position the layer's next call has if nothing moved
        int built = 0;             ///< chunks that have their summaries
        int now = 0;               ///< the pool's count of tokens
    };
    bool take(uint8_t*& p, uint64_t bytes, std::string& err);
    void moved(Layer& l, int64_t pos);
    void one(const Layer& l, const Feed& f, int row);
    void tiles(const Layer& l, const Feed& f);

    Shape s_;
    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    std::vector<Layer> layers_;
    uint8_t *card_ = nullptr, *ram_ = nullptr;
    uint8_t* lent_ = nullptr;
    const uint8_t* staged_in_ = nullptr;   ///< where the last prompt call's chunks lie, which a call that goes on finds there
    // the work of a call, laid out as the kernels say
    float *score_ = nullptr, *top_ = nullptr, *bias_ = nullptr, *part_ = nullptr;
    uint8_t *ref_ = nullptr, *own_stage_ = nullptr;
    uint32_t *bits_ = nullptr, *have_ = nullptr;
    int *list_ = nullptr, *place_ = nullptr;
};

}  // namespace basalt::oldgpu::zha
