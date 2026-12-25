// src/oldgpu/dense.cpp - see dense.hpp.
#include "oldgpu/dense.hpp"

#include "backend/common/mx_gemm.hpp"
#include "backend/common/weight_memory.hpp"

#include <algorithm>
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

}  // namespace

uint64_t matrix_bytes(int type, int64_t n_out, int64_t n_in) {
    switch (type) {
        case kQ8: return static_cast<uint64_t>(n_out * mx::q8_row_bytes(n_in));
        case kBf16: return static_cast<uint64_t>(n_out * n_in) * 2;
        case kMxfp8: return static_cast<uint64_t>(n_out * mx::mxfp8_row_bytes(n_in));
        default: return 0;
    }
}

uint64_t matrix_tail(int type, int64_t n_in) { return type == kQ8 && mmq::built() ? mmq::read_past_bytes(type, n_in) : 0; }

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

Dense::~Dense() {
    auto& mem = backend::WeightMemory::instance();
    for (void* p : {static_cast<void*>(half_), codes_, codes_low_, static_cast<void*>(same_), static_cast<void*>(spans_)})
        if (p != nullptr) mem.free(p);
}

uint64_t Dense::bytes(int rows, int n_in, bool q8) {
    const uint64_t n = static_cast<uint64_t>(std::min(rows, kPiece));
    return n * static_cast<uint64_t>(n_in) * 2 + (q8 ? 2 * mmq::q8_bytes(static_cast<int64_t>(n), n_in) + n * 12 + 8 : 0);
}

bool Dense::open(int rows, int n_in, bool q8, std::string& err) {
    rows = std::min(rows, kPiece);
    auto& mem = backend::WeightMemory::instance();
    cudaError_t e = mem.alloc(reinterpret_cast<void**>(&half_), static_cast<size_t>(rows) * n_in * 2);
    if (e == cudaSuccess && q8 && int8_cores()) {
        const size_t codes = mmq::q8_bytes(rows, n_in);
        std::vector<int32_t> spans(2 * (static_cast<size_t>(rows) + 1));
        for (int n = 0; n <= rows; ++n) spans[2 * static_cast<size_t>(n) + 1] = n;
        if ((e = mem.alloc(&codes_, codes)) == cudaSuccess && (e = mem.alloc(&codes_low_, codes)) == cudaSuccess &&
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
    m.int8 = m.type == kQ8 && int8_ && mmq::fits(kQ8, m.n_out) && mmq::read_past_bytes(kQ8, m.n_in) <= m.tail;
    if (m.int8) mmq::load(kQ8, m.n_out, false, true);
}

bool Dense::run(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x) {
    const bool held = same_x && coded_ == x;
    coded_ = nullptr;
    if (m.type == kQ8 && !(cores && m.int8)) return mx::q8_rows(s, {m.w, m.n_out, m.n_in}, x, out, rows, err);
    if (!cores) return m.type == kBf16 ? mx::bf16_rows(s, bf16(m), x, out, rows, err) : mx::mxfp8_rows(s, mxfp8(m), x, out, rows, err);
    for (int r = 0; r < rows; r += kPiece) {
        const int n = std::min(kPiece, rows - r);
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(m.n_in);
        float* to = out + static_cast<size_t>(r) * static_cast<size_t>(m.n_out);
        if (m.type == kBf16 && !mx::bf16_batch(s, bf16(m), xr, to, n, half_, err)) return false;
        if (m.type == kMxfp8 && !mx::mxfp8_batch(s, mxfp8(m), xr, to, n, half_, err)) return false;
        if (m.type != kQ8) continue;
        if (!held) mmq::quantize(xr, nullptr, codes_, kQ8, m.n_in, m.n_in, n, s, codes_low_);
        mmq::Product p;
        p.w = m.w, p.type = kQ8, p.w_rows = m.n_out, p.w_cols = m.n_in, p.expert_bytes = matrix_bytes(kQ8, m.n_out, m.n_in), p.n = 1;
        p.xq = codes_, p.xq_low = codes_low_, p.bounds = spans_ + 2 * n, p.ids = same_, p.total_rows = p.max_rows = n;
        p.dst = to, p.ld_dst = m.n_out;
        int8_->run(p, s);
    }
    if (m.type == kQ8 && rows <= kPiece) coded_ = x;
    return true;
}

}  // namespace basalt::oldgpu
