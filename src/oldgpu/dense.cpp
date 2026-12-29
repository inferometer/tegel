// src/oldgpu/dense.cpp - see dense.hpp.
#include "oldgpu/dense.hpp"

#include "backend/common/lowbit_geometry.hpp"
#include "backend/common/mx_gemm.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/log.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/q16_rows.hpp"
#include "oldgpu/q8_rows.hpp"
#include "oldgpu/q8_columns.hpp"
#include "oldgpu/q8_window.hpp"
#include "oldgpu/row_product.hpp"

#include <algorithm>
#include <mutex>
#include <set>
#include <tuple>
#include <utility>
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

bool has_columns(const Matrix& m) { return m.type == kQ8 && !m.on_cpu && Q8Shape{m.n_out, m.n_in}.has_columns(); }

uint64_t other_form_bytes(const Matrix& m) { return matrix_bytes(m.type, m.n_out, m.n_in) + m.tail; }

bool lay(cudaStream_t s, Matrix& m, bool by_column, uint8_t*& spare, std::string& err) {
    if (m.by_column == by_column) return true;
    const Q8Shape shape{m.n_out, m.n_in};
    const cudaError_t e = by_column ? q8_to_columns(s, shape, m.w, spare) : q8_to_rows(s, shape, m.w, spare);
    if (e != cudaSuccess) return err = std::string("a matrix's other form: ") + cudaGetErrorString(e), false;
    spare = const_cast<uint8_t*>(std::exchange(m.w, spare));
    m.by_column = by_column;
    return true;
}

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

bool few_takes(uint64_t types, int type, int64_t n_in) {
    return type >= 0 && type < 64 && ((types >> type) & 1) != 0 && q8_rows_take(static_cast<backend::QuantFormat>(type), n_in);
}

std::string few_names(uint64_t types) {
    using F = backend::QuantFormat;
    const std::pair<uint64_t, const char*> groups[] = {{kFewLow, "IQ1 to IQ3"}, {few_types({F::IQ4_XS, F::IQ4_NL}), "IQ4"},
                                                       {few_types({F::Q2_K, F::Q3_K, F::Q4_K, F::Q5_K, F::Q6_K}), "Q2_K to Q6_K"}};
    std::vector<std::string> names;
    for (const auto& [bits, words] : groups)
        if ((types & bits) == bits) names.emplace_back(words), types &= ~bits;
    for (int type = 0; type < 64; ++type)
        if (((types >> type) & 1) != 0) names.emplace_back(backend::quant_format_name(static_cast<F>(type)));
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) out += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
    return out;
}

int Dense::Room::rounded() const {
    int n = 0;
    for (int type = 0; few > 0 && type < 64; ++type) n += ((few_types >> type) & 1) != 0 ? takes[type] : 0;
    return n;
}

void Dense::Room::need(int type, int width) {
    ++matrices;
    if (few_takes(~uint64_t{0}, type, width)) ++takes[type];
    n_in = std::max(n_in, width);
    half = half || on_half(type);
    codes = codes || !on_half(type);
    wide = wide || on_wide(type);
}

static uint64_t few_bytes(const Dense::Room& r) { return r.few_fine ? q16_codes_bytes(r.few, r.n_in) : q8_codes_bytes(r.few, r.n_in); }

uint64_t Dense::Room::bytes() const {
    const uint64_t n = static_cast<uint64_t>(std::min(rows, kPiece));
    return (half ? n * static_cast<uint64_t>(n_in) * 2 : 0) + static_cast<uint64_t>(columns_out) * 32 * 4 +
           (few > 0 ? few_bytes(*this) : 0) + (codes ? (wide ? 2 : 1) * mmq::q8_bytes(static_cast<int64_t>(n), n_in) + n * 12 + 8 : 0);
}

Dense::~Dense() {
    auto& mem = backend::WeightMemory::instance();
    for (void* p : {static_cast<void*>(half_), static_cast<void*>(sums_), codes_, codes_low_, few_, static_cast<void*>(same_), static_cast<void*>(spans_), static_cast<void*>(part_ids_), static_cast<void*>(part_bounds_)})
        if (p != nullptr) mem.free(p);
}

bool Dense::open(const Room& room, std::string& err) {
    const int rows = std::min(room.rows, kPiece);
    half_cores_ = room.half_cores, rows_ = rows;
    auto& mem = backend::WeightMemory::instance();
    cudaError_t e = cudaSuccess;
    if (room.half) e = mem.alloc(reinterpret_cast<void**>(&half_), static_cast<size_t>(rows) * static_cast<size_t>(room.n_in) * 2);
    if (e == cudaSuccess && room.columns_out > 0) e = mem.alloc(reinterpret_cast<void**>(&sums_), static_cast<size_t>(room.columns_out) * 32 * 4);
    if (e == cudaSuccess && room.few > 0 && (e = mem.alloc(&few_, few_bytes(room))) == cudaSuccess) few_rows_ = room.few, few_types_ = room.few_types, few_fine_ = room.few_fine;
    if (e == cudaSuccess && room.codes && int8_cores()) {
        const size_t codes = mmq::q8_bytes(rows, room.n_in);
        std::vector<int32_t> spans(2 * (static_cast<size_t>(rows) + 1));
        for (int n = 0; n <= rows; ++n) spans[2 * static_cast<size_t>(n) + 1] = n;
        if ((e = mem.alloc(&codes_, codes)) == cudaSuccess && (!room.wide || (e = mem.alloc(&codes_low_, codes)) == cudaSuccess) &&
            (e = mem.alloc(reinterpret_cast<void**>(&same_), static_cast<size_t>(rows) * 4)) == cudaSuccess &&
            (e = mem.alloc(reinterpret_cast<void**>(&spans_), spans.size() * 4)) == cudaSuccess &&
            (e = mem.alloc(reinterpret_cast<void**>(&part_ids_), kMostParts * kSumRows * 4)) == cudaSuccess &&
            (e = mem.alloc(reinterpret_cast<void**>(&part_bounds_), (kMostParts + 1) * 4)) == cudaSuccess &&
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
    if (ld_out == 0) ld_out = m.n_out;
    float by = m.scale;
    if (!multiply(s, m, x, out, rows, cores, err, same_x, ld_out, by)) return false;
    if (by != 1.0f || m.scales != nullptr) scale_rows(out, rows, m.n_out, ld_out, by, m.scales, s);
    return true;
}

bool Dense::multiply(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, bool cores, std::string& err, bool same_x, int64_t ld_out, float& by) {
    if (!same_x) coded_ = few_of_ = nullptr;
    const int ld = static_cast<int>(ld_out);
    cores = cores && (half_cores_ || !on_half(m.type));
    if (m.by_column) {
        if (cores && m.int8) return err = "a matrix by columns has no product on the tensor cores", false;
        cudaError_t e = cudaSuccess;
        for (int r = 0; e == cudaSuccess && r < rows; ++r)
            e = q8_by_column(s, {m.n_out, m.n_in}, m.w, x + static_cast<size_t>(r) * static_cast<size_t>(m.n_in), out + static_cast<size_t>(r) * static_cast<size_t>(ld_out), sums_);
        if (e != cudaSuccess) err = std::string("a product by columns: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
    if (!cores && few_rows_ > 0 && few_takes(few_types_, m.type, m.n_in)) return few_codes(s, m, x, out, rows, err, same_x, ld_out);
    if ((m.on_cpu && !cores) || (!on_half(m.type) && !(cores && m.int8))) {
        if (m.type == kQ8 && !m.on_cpu && rows > 1) {   // one read of the weights for the rows
            const cudaError_t e = q8_window(s, m.w, m.n_out, m.n_in, x, out, ld, rows);
            if (e != cudaSuccess) err = std::string("a window's product: ") + cudaGetErrorString(e);
            return e == cudaSuccess;
        }
        if (m.type == kQ8 && !m.on_cpu) return mx::q8_rows(s, {m.w, m.n_out, m.n_in}, x, out, rows, err, ld);
        const auto type = static_cast<backend::QuantFormat>(m.type);
        const float scale = row_product_scales(type) ? by : 1.0f;   // at the kernel's store: a launch less
        if (row_product_scales(type)) by = 1.0f;
        return row_product(s, type, m.w, m.n_out, m.n_in, x, out, ld_out, rows, err, scale);
    }
    if (!cores && m.type == kMxfp8 && rows > 1) {   // as Q8_0 above
        const cudaError_t e = mxfp8_window(s, m.w, m.n_out, m.n_in, x, out, ld, rows);
        if (e != cudaSuccess) err = std::string("a window's product: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
    if (!cores) return m.type == kBf16 ? mx::bf16_rows(s, bf16(m), x, out, rows, err, ld) : mx::mxfp8_rows(s, mxfp8(m), x, out, rows, err, ld);
    const int layout = on_half(m.type) ? -1 : 2 * mmq::activation_layout(m.type) + (on_wide(m.type) ? 1 : 0);
    const bool held = layout >= 0 && coded_ == x && coded_as_ == layout;
    for (int r = 0; r < rows; r += kPiece) {
        const int n = std::min(kPiece, rows - r);
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(m.n_in);
        float* to = out + static_cast<size_t>(r) * static_cast<size_t>(ld_out);
        if (m.type == kBf16 && !mx::bf16_batch(s, bf16(m), xr, to, n, half_, err, ld)) return false;
        if (m.type == kMxfp8 && !mx::mxfp8_batch(s, mxfp8(m), xr, to, n, half_, err, ld)) return false;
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

bool Dense::sums(int type, int n_out) { return !on_half(type) && int8_cores() && mmq::supported(type) && mmq::fits(type, n_out); }

void Dense::load(Sum& m) const {
    bool one = m.parts.size() > 1 && m.parts.size() <= kMostParts;
    for (Matrix& p : m.parts) {
        load(p);
        one = one && p.int8 && p.type == m.parts.front().type && p.scales == nullptr;
    }
    const uint64_t held = matrix_bytes(m.parts.front().type, m.parts.front().n_out, m.parts.front().n_in);
    for (size_t j = 1; one && j < m.parts.size(); ++j) one = m.parts[j].w == m.parts[0].w + j * held;
    m.one = one;
}

bool Dense::run(cudaStream_t s, const Sum& m, const float* x, int64_t next, int64_t ld, float* each, float* out, int rows, bool cores, std::string& err) {
    const Matrix& a = m.parts.front();
    const int parts = static_cast<int>(m.parts.size());
    if (!(m.one && cores && rows <= kSumRows && parts * rows <= rows_)) {
        for (int j = 0; j < parts; ++j) {
            // rows of other inputs between a part's: one at a time
            for (int r = 0; r < rows; r += ld == a.n_in ? rows : 1)
                if (!run(s, m.parts[static_cast<size_t>(j)], x + j * next + r * ld, (j == 0 ? out : each) + static_cast<int64_t>(r) * a.n_out, ld == a.n_in ? rows : 1, cores, err)) return false;
            if (j > 0) add(out, each, static_cast<int64_t>(rows) * a.n_out, s);
        }
        return true;
    }
    coded_ = nullptr;
    const int n = parts * rows;
    float scales[kMostParts];
    for (int j = 0; j < parts; ++j) scales[j] = m.parts[static_cast<size_t>(j)].scale;
    part_rows(part_ids_, part_bounds_, parts, rows, static_cast<int>(next / a.n_in), static_cast<int>(ld / a.n_in), s);
    void* low = on_wide(a.type) ? codes_low_ : nullptr;
    mmq::quantize(x, part_ids_, codes_, a.type, a.n_in, a.n_in, n, s, low);
    mmq::Product p;
    p.w = a.w, p.type = a.type, p.w_rows = a.n_out, p.w_cols = a.n_in, p.expert_bytes = matrix_bytes(a.type, a.n_out, a.n_in), p.n = parts;
    p.xq = codes_, p.xq_low = low, p.bounds = part_bounds_, p.ids = same_, p.total_rows = n, p.max_rows = rows;
    p.dst = each, p.ld_dst = a.n_out;
    int8_->run(p, s);
    sum_parts(each, scales, parts, rows, a.n_out, out, s);
    return true;
}

bool Dense::few_codes(cudaStream_t s, const Matrix& m, const float* x, float* out, int rows, std::string& err, bool same_x, int64_t ld_out) {
    const Q8Codes codes = few_fine_ ? Q8Codes{} : q8_codes_at(few_, few_rows_, m.n_in);
    const Q16Codes fine = few_fine_ ? q16_codes_at(few_, few_rows_, m.n_in) : Q16Codes{};
    const auto type = static_cast<backend::QuantFormat>(m.type);
    cudaError_t e = cudaSuccess;
    for (int r = 0; e == cudaSuccess && r < rows; r += few_rows_) {
        const int n = std::min(few_rows_, rows - r);
        const float* from = x + static_cast<size_t>(r) * static_cast<size_t>(m.n_in);
        float* to = out + static_cast<size_t>(r) * static_cast<size_t>(ld_out);
        if (!(same_x && few_of_ == from)) e = few_fine_ ? q16_codes(s, from, n, m.n_in, fine) : q8_codes(s, from, n, m.n_in, codes);
        few_of_ = from;
        if (e == cudaSuccess) e = few_fine_ ? q16_product(s, type, m.w, m.n_out, m.n_in, fine, n, to, ld_out) : q8_product(s, type, m.w, m.n_out, m.n_in, codes, n, to, ld_out);
    }
    if (e != cudaSuccess) err = std::string("a product with rounded activations: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

}  // namespace basalt::oldgpu
