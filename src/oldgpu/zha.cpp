// src/oldgpu/zha.cpp - see zha.hpp: what the index keeps, and the order of a call's launches.
#include "oldgpu/zha.hpp"

#include "basalt/core/on_device.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/zha_kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::oldgpu::zha {

namespace {
constexpr size_t kCodes4 = kDim / 2, kCodes8 = kDim, kScales = kDim / 32;   // bytes, bytes and scales of a row

void lay(ChunkBuffers& b, Rows4& r, size_t rows) { b(r.k, rows * kCodes4), b(r.kd, rows * kScales), b(r.v, rows * kCodes4), b(r.vd, rows * kScales); }

void lay_ring(ChunkBuffers& b, Ring8& r, const Shape& s) {
    r.cells = s.ring();
    const size_t rows = static_cast<size_t>(r.cells) * s.kv_heads;
    b(r.k, rows * kCodes8), b(r.kd, rows * kScales), b(r.v, rows * kCodes8), b(r.vd, rows * kScales);
}

/// A layer's summaries, pool and reference queries.
struct Kept {
    Sums sums;
    Pool pool;
    float* refs = nullptr;
};
void lay_kept(ChunkBuffers& b, Kept& k, const Shape& s) {
    const size_t heads = static_cast<size_t>(s.kv_heads), chunks = static_cast<size_t>(s.chunks());
    lay(b, k.sums.at, heads * chunks * kRefs), b(k.sums.bias, heads * chunks * kRefs);
    lay(b, k.pool.at, heads * kPool * kChunk);
    b(k.pool.owner, heads * kPool), b(k.pool.stamp, heads * kPool), b(k.pool.map, heads * chunks), b(k.pool.hand, heads);
    b(k.refs, heads * kRefs * kDim);
}

/// A call's work. A token's scores are every head's, a prompt's one key/value head's at a time.
struct Work {
    float *score = nullptr, *top = nullptr, *bias = nullptr, *part = nullptr;
    uint8_t *ref = nullptr, *stage = nullptr;
    uint32_t *bits = nullptr, *have = nullptr;
    int *list = nullptr, *place = nullptr;
};
uint64_t stage_bytes(const Shape& s) {   // one key/value head's
    ChunkBuffers b(nullptr);
    Rows4 r;
    lay(b, r, static_cast<size_t>(s.chunks()) * kChunk);
    return b.bytes();
}
void lay_work(ChunkBuffers& b, Work& w, const Shape& s) {
    const size_t rows = static_cast<size_t>(s.rows), chunks = static_cast<size_t>(s.chunks()), heads = static_cast<size_t>(s.kv_heads);
    const size_t scores = std::max(kPer * rows, kPer * heads) * chunks;
    b(w.score, scores), b(w.ref, scores), b(w.top, kPer * rows);
    b(w.bits, std::max(static_cast<size_t>(s.tiles()), heads) * (chunks / 32)), b(w.have, heads * (chunks / 32));
    b(w.list, heads * kListInts), b(w.place, heads * (kMost + 1));
    b(w.bias, kPer * rows * static_cast<size_t>(s.extent));
    b(w.part, std::max(kPer * rows * (kTileExact + kTileTail), kPer * heads * (kTokenExact + kTokenTail)) * kPartFloats);
    b(w.stage, stage_bytes(s));
}

uint64_t rows_bytes(const Shape& s) {   // a layer's, in RAM
    ChunkBuffers b(nullptr);
    Rows4 r;
    lay(b, r, static_cast<size_t>(s.context) * s.kv_heads);
    return b.bytes();
}
}  // namespace

uint64_t Index::ring_bytes(const Shape& s) {
    ChunkBuffers b(nullptr);
    Ring8 r;
    lay_ring(b, r, s);
    return b.bytes();
}
uint64_t Index::card_bytes(const Shape& s) {
    ChunkBuffers b(nullptr);
    Kept k;
    Work w;
    for (int l = 0; l < s.layers; ++l) lay_kept(b, k, s);
    lay_work(b, w, s);
    return b.bytes();
}
uint64_t Index::staged_bytes(const Shape& s) { return stage_bytes(s) * static_cast<uint64_t>(s.kv_heads); }
uint64_t Index::ram_bytes(const Shape& s) { return rows_bytes(s) * static_cast<uint64_t>(s.layers); }

std::string Index::refused(const Shape& s) {
    if (s.kv_heads < 1 || s.layers < 1 || s.rows < 1) return "a model without layers for it";
    if (s.context < 1 || s.context > kMaxContext) return "a context of " + std::to_string(s.context) + " tokens; it takes up to " + std::to_string(kMaxContext);
    if (s.extent < 0 || s.extent > kRecent || s.n_rel < 0 || s.n_rel > 16) return "a bias that reaches past the keys it reads exactly";
    if (s.tiles() > 4 * kChunk) return "calls of " + std::to_string(s.rows) + " rows";
    return {};
}

Index::~Index() {
    if (card_ != nullptr) {
        const core::OnDevice on(device_);
        cudaFree(card_);
    }
    if (ram_ != nullptr) cudaFreeHost(ram_);
}

bool Index::open(const Shape& s, const float* refs, int device, cudaStream_t stream, std::string& err) {
    if (err = refused(s); !err.empty()) return err = "the index does not take " + err, false;
    s_ = s, device_ = device, stream_ = stream;
    const core::OnDevice on(device);
    const auto failed = [&](const char* what, uint64_t bytes, cudaError_t e) {
        return err = std::string(what) + " (" + std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(e), false;
    };
    void *card = nullptr, *ram = nullptr;
    if (const cudaError_t e = cudaHostAlloc(&ram, ram_bytes(s), cudaHostAllocMapped | cudaHostAllocPortable); e != cudaSuccess)
        return failed("the index's keys and values in RAM", ram_bytes(s), e);
    ram_ = static_cast<uint8_t*>(ram);
    if (const cudaError_t e = cudaMalloc(&card, card_bytes(s)); e != cudaSuccess) return failed("the index on the card", card_bytes(s), e);
    card_ = static_cast<uint8_t*>(card);
    ChunkBuffers b(card_), r(ram_);
    layers_.resize(static_cast<size_t>(s.layers));
    const size_t per = static_cast<size_t>(s.kv_heads) * kRefs * kDim;
    for (size_t l = 0; l < layers_.size(); ++l) {
        Kept k;
        lay_kept(b, k, s);
        lay(r, layers_[l].rows, static_cast<size_t>(s.context) * s.kv_heads);
        layers_[l].sums = k.sums, layers_[l].pool = k.pool, layers_[l].refs = k.refs;
        if (const cudaError_t e = cudaMemcpy(k.refs, refs + l * per, per * sizeof(float), cudaMemcpyHostToDevice); e != cudaSuccess)
            return failed("the reference queries", per * sizeof(float), e);
        forget(k.pool, s.kv_heads, s.chunks(), stream);
    }
    Work w;
    lay_work(b, w, s);
    score_ = w.score, top_ = w.top, bias_ = w.bias, part_ = w.part, ref_ = w.ref, own_stage_ = w.stage;
    bits_ = w.bits, have_ = w.have, list_ = w.list, place_ = w.place;
    return true;
}

void Index::place_ring(int layer, uint8_t* at) {
    ChunkBuffers b(at);
    lay_ring(b, layers_[static_cast<size_t>(layer)].ring, s_);
}

void Index::rows_written() {
    for (Layer& l : layers_) l.built = 0, l.next = -1;
}

void Index::parts(int layer, Part (&p)[kParts]) const {
    const Rows4& r = layers_[static_cast<size_t>(layer)].rows;
    const size_t heads = static_cast<size_t>(s_.kv_heads);
    p[0] = {r.k, heads * kCodes4}, p[1] = {reinterpret_cast<uint8_t*>(r.kd), heads * kScales * sizeof(uint16_t)};
    p[2] = {r.v, heads * kCodes4}, p[3] = {reinterpret_cast<uint8_t*>(r.vd), heads * kScales * sizeof(uint16_t)};
}

/// The conversation is at another place than the layer's last call left it: what lies past `pos` is not its own any more. The
/// ring came back with the conversation's state.
void Index::moved(Layer& l, int64_t pos) {
    const int whole = static_cast<int>(pos / kChunk);
    l.built = std::min(l.built, whole);
    summarize(l.refs, l.rows, l.built, whole, s_.kv_heads, s_.chunks(), l.sums, stream_);
    l.built = whole;
    if (l.now > 0) forget(l.pool, s_.kv_heads, s_.chunks(), stream_);
    l.now = 0;
}

void Index::one(const Layer& l, const Feed& f, int row) {
    const int chunks = s_.chunks();
    const float* q = f.q + static_cast<size_t>(row) * s_.n_head() * kDim;
    score_token(q, l.sums, s_.kv_heads, chunks, l.built, score_, ref_, stream_);
    choose_token(score_, s_.kv_heads, chunks, f.pos + row, bits_, list_, stream_);
    pool(l.rows, l.pool, list_, place_, s_.kv_heads, chunks, l.now, stream_);
    token_attention(f, row, s_, l.ring, l.sums, l.pool, score_, ref_, bits_, list_, place_, part_, stream_);
}

void Index::tiles(const Layer& l, const Feed& f) {
    Tiles t;
    t.kv_heads = s_.kv_heads, t.chunks = s_.chunks(), t.built = l.built, t.pos = f.pos, t.rows = f.rows;
    t.score = score_, t.top = top_, t.ref = ref_, t.bits = bits_;
    const size_t words = static_cast<size_t>(t.chunks / 32), head_bytes = stage_bytes(s_);
    // in lent places every head's chunks stay from call to call: a layer's rows then bring a chunk once
    const bool keeps = lent_ != nullptr && f.goes_on && staged_in_ == lent_;
    const auto clear = [&](uint32_t* have, size_t n) {
        if (cudaMemsetAsync(have, 0, n * sizeof(uint32_t), stream_) != cudaSuccess) throw std::runtime_error("the index: clearing what is staged");
    };
    if (!keeps) clear(have_, words * static_cast<size_t>(s_.kv_heads));
    for (int g = 0; g < s_.kv_heads; ++g) {
        t.g = g;
        uint32_t* const have = have_ + static_cast<size_t>(g) * words;
        Rows4 stage_at;
        ChunkBuffers b(lent_ != nullptr ? lent_ + static_cast<size_t>(g) * head_bytes : own_stage_);
        lay(b, stage_at, static_cast<size_t>(t.chunks) * kChunk);
        score_tiles(t, f.q, l.sums, s_.cores, stream_);
        choose_tiles(t, stream_);
        stage(t, l.rows, stage_at, have, stream_);
        tile_attention(t, f, s_, l.ring, stage_at, l.sums, bias_, part_, stream_);
    }
    staged_in_ = lent_;
}

void Index::attend(int layer, const Feed& f) {
    if (layer < 0 || layer >= s_.layers || f.rows < 1 || f.rows > s_.rows || f.pos < 0 || f.pos + f.rows > s_.context)
        throw std::invalid_argument("the index: rows outside its layers, its calls or its context");
    Layer& l = layers_[static_cast<size_t>(layer)];
    if (l.ring.cells == 0) throw std::logic_error("the index: a layer without its ring");
    if (f.pos != l.next) moved(l, f.pos);
    store(f, s_.kv_heads, l.rows, l.ring, stream_);
    const int whole = static_cast<int>((f.pos + f.rows) / kChunk);
    summarize(l.refs, l.rows, l.built, whole, s_.kv_heads, s_.chunks(), l.sums, stream_);
    l.built = std::max(l.built, whole);
    l.next = f.pos + f.rows;
    if (f.prompt) return tiles(l, f);
    for (int r = 0; r < f.rows; ++r) ++l.now, one(l, f, r);
}

}  // namespace basalt::oldgpu::zha
