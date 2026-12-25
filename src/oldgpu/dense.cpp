// src/oldgpu/dense.cpp - see dense.hpp.
#include "oldgpu/dense.hpp"

#include "backend/common/lowbit_geometry.hpp"
#include "backend/common/mx_gemm.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/log.hpp"
#include "oldgpu/row_product.hpp"

#include <algorithm>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

namespace basalt::oldgpu {
namespace mx = backend::mx;
namespace mmq = prefill::mmq;

namespace {

mx::Mxfp8 mxfp8(const Matrix& m) { return {m.w, m.n_out, m.n_in, m.top}; }
mx::Bf16 bf16(const Matrix& m) { return {reinterpret_cast<const uint16_t*>(m.w), m.n_out, m.n_in, m.top}; }

/// Whether the current card has the int8 products.
bool int8_cores() {
    int device = 0, major = 0, minor = 0;
    return mmq::built() && cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && 10 * major + minor >= mmq::kLeastCc;
}

bool on_half(int type) { return type == kBf16 || type == kMxfp8; }
/// Weights of 8 bits lose to 8-bit activations what they hold over fewer bits.
bool on_wide(int type) { return type == kQ8; }

/// Once a type and shape.
void say_fp32(const Matrix& m) {
    static std::mutex mu;
    static std::set<std::tuple<int, int, int>> said;
    const std::lock_guard<std::mutex> lk(mu);
    if (!said.emplace(m.type, m.n_out, m.n_in).second) return;
    log::warn("basalt", "no int8 product takes the %d x %d matrices in %s on this card: a long prompt multiplies them in FP32, which is slow", m.n_out, m.n_in,
              backend::quant_format_name(static_cast<backend::QuantFormat>(m.type)));
}

}  // namespace

uint64_t matrix_bytes(int type, int64_t n_out, int64_t n_in) {
    switch (type) {
        case kQ8: return static_cast<uint64_t>(n_out * mx::q8_row_bytes(n_in));
        case kBf16: return static_cast<uint64_t>(n_out * n_in) * 2;
        case kMxfp8: return static_cast<uint64_t>(n_out * mx::mxfp8_row_bytes(n_in));
        default: {
            const auto f = static_cast<backend::QuantFormat>(type);
            if (n_in % 256 != 0 || !row_product_takes(f, n_in)) return 0;
            return static_cast<uint64_t>(n_out * (n_in / backend::lowbit::block_elems(f)) * backend::lowbit::block_bytes(f));
        }
    }
}

uint64_t matrix_tail(int type, int64_t n_in) { return !on_half(type) && mmq::built() && mmq::supported(type) ? mmq::read_past_bytes(type, n_in) : 0; }

bool find_top(const uint8_t* host, Matrix& m) {
    if (m.type == kMxfp8) {
        mx::Mxfp8 t = mxfp8(m);
        const bool held = mx::mxfp8_top(host, t);
        m.top = t.top;
        return held;
    }
    if (m.type == kBf16) {
        mx::Bf16 t = bf16(m);
        mx::bf16_top(reinterpret_cast<const uint16_t*>(host), t);
        m.top = t.top;
    }
    return true;
}

void Dense::Room::need(int type, int width) {
    n_in = std::max(n_in, width);
    half = half || on_half(type);
    codes = codes || !on_half(type);
    wide = wide || on_wide(type);
}

uint64_t Dense::Room::bytes() const {
    const uint64_t n = static_cast<uint64_t>(std::min(rows, kPiece));
    return (half ? n * static_cast<uint64_t>(n_in) * 2 : 0) +
           (codes ? (wide ? 2 : 1) * mmq::q8_bytes(static_cast<int64_t>(n), n_in) + n * 12 + 8 : 0);
}

Dense::~Dense() {
    auto& mem = backend::WeightMemory::instance();
    for (void* p : {static_cast<void*>(half_), codes_, codes_low_, static_cast<void*>(same_), static_cast<void*>(spans_)})
        if (p != nullptr) mem.free(p);
}

bool Dense::open(const Room& room, std::string& err) {
    half_cores_ = room.half_cores;
    const int rows = std::min(room.rows, kPiece);
    auto& mem = backend::WeightMemory::instance();
    cudaError_t e = cudaSuccess;
    if (room.half) e = mem.alloc(reinterpret_cast<void**>(&half_), static_cast<size_t>(rows) * static_cast<size_t>(room.n_in) * 2);
    if (e == cudaSuccess && room.codes && int8_cores()) {
        const size_t codes = mmq::q8_bytes(rows, room.n_in);
        std::vector<int32_t> spans(2 * (static_cast<size_t>(rows) + 1));
        for (int n = 0; n <= rows; ++n) spans[2 * static_cast<size_t>(n) + 1] = n;
        if ((e = mem.alloc(&codes_, codes)) == cudaSuccess && (!room.wide || (e = mem.alloc(&codes_low_, codes)) == cudaSuccess) &&
            (e = mem.alloc(reinterpret_cast<void**>(&same_), static_cast<size_t>(rows) * 4)) == cudaSuccess &&
            (e = mem.alloc(reinterpret_cast<void**>(&spans_), spans.size() * 4)) == cudaSuccess &&
            (e = cudaMemcpy(spans_, spans.data(), spans.size() * 4, cudaMemcpyHostToDevice)) == cudaSuccess) {
            mmq::iota(same_, rows, nullptr);
            int8_ = std::make_unique<mmq::Context>();
        }
    }
    if (e != cudaSuccess) err = std::string("the dense products' buffers: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

void Dense::load(Matrix& m) const {
    const bool codes = int8_ && !on_half(m.type);
    const bool taken = codes && mmq::supported(m.type) && (!on_wide(m.type) || codes_low_ != nullptr) && mmq::read_past_bytes(m.type, m.n_in) <= m.tail;
    m.int8 = taken && mmq::fits(m.type, m.n_out);   // which says itself when a card has no tile
    if (m.int8) mmq::load(m.type, m.n_out, false, on_wide(m.type));
    else if (codes && !taken) say_fp32(m);
}

bool Dense::run(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x, int64_t ld_out) {
    if (!same_x) coded_ = nullptr;
    if (ld_out == 0) ld_out = m.n_out;
    cores = cores && (half_cores_ || !on_half(m.type));
    const bool lanes = m.on_cpu && !cores;
    if (!lanes && ld_out != m.n_out && rows > 1 && (on_half(m.type) || (m.type == kQ8 && !(cores && m.int8))))
        return err = "rows of out apart: not for the products of type " + std::to_string(m.type), false;
    if (lanes || (!on_half(m.type) && !(cores && m.int8))) {
        if (m.type == kQ8 && !m.on_cpu) return mx::q8_rows(s, {m.w, m.n_out, m.n_in}, x, out, rows, err);
        return row_product(s, static_cast<backend::QuantFormat>(m.type), m.w, m.n_out, m.n_in, x, out, ld_out, rows, err);
    }
    if (!cores) return m.type == kBf16 ? mx::bf16_rows(s, bf16(m), x, out, rows, err) : mx::mxfp8_rows(s, mxfp8(m), x, out, rows, err);
    const int layout = on_half(m.type) ? -1 : 2 * mmq::activation_layout(m.type) + (on_wide(m.type) ? 1 : 0);
    const bool held = layout >= 0 && coded_ == x && coded_as_ == layout;
    for (int r = 0; r < rows; r += kPiece) {
        const int n = std::min(kPiece, rows - r);
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(m.n_in);
        float* to = out + static_cast<size_t>(r) * static_cast<size_t>(ld_out);
        if (m.type == kBf16 && !mx::bf16_batch(s, bf16(m), xr, to, n, half_, err)) return false;
        if (m.type == kMxfp8 && !mx::mxfp8_batch(s, mxfp8(m), xr, to, n, half_, err)) return false;
        if (on_half(m.type)) continue;
        void* low = on_wide(m.type) ? codes_low_ : nullptr;
        if (!held) mmq::quantize(xr, nullptr, codes_, m.type, m.n_in, m.n_in, n, s, low);
        mmq::Product p;
        p.w = m.w, p.type = m.type, p.w_rows = m.n_out, p.w_cols = m.n_in, p.expert_bytes = matrix_bytes(m.type, m.n_out, m.n_in), p.n = 1;
        p.xq = codes_, p.xq_low = low, p.bounds = spans_ + 2 * n, p.ids = same_, p.total_rows = p.max_rows = n;
        p.dst = to, p.ld_dst = ld_out;
        int8_->run(p, s);
    }
    if (layout >= 0) coded_ = rows <= kPiece ? x : nullptr, coded_as_ = layout;
    return true;
}

}  // namespace basalt::oldgpu
