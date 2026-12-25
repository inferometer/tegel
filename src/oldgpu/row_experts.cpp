// src/oldgpu/row_experts.cpp - see row_experts.hpp.
#include "oldgpu/row_experts.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/mxfp4_by_column.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <set>
#include <type_traits>
#include <utility>

namespace basalt::oldgpu {
namespace mmq = prefill::mmq;
namespace mx = backend::mx;

namespace {

constexpr int kMxfp4 = static_cast<int>(backend::QuantFormat::MXFP4), kMxfp8 = static_cast<int>(backend::QuantFormat::MXFP8);

/// Floats between the products for each pair.
size_t hidden_width(const ExpertShape& s, bool rounded) { return static_cast<size_t>(s.n_ff) * (s.gated && rounded ? 3 : 1); }

/// Whether a layer's long chunks take the rounded products. Its types and sizes and what all cards have decide, so every
/// card does the same.
bool layer_rounds(const ExpertShape& s, const ExpertLayer& l, const ExpertActivation& a, bool half_cores) {
    const auto takes = [&](int type, int64_t rows) { return type == kMxfp8 ? half_cores : mmq::fits(type, rows); };
    const int64_t up_rows = static_cast<int64_t>(s.n_ff) * (s.gated ? 2 : 1);
    const float cap = a.up_softcap * (s.gated ? a.gate_softcap : a.up_softcap);   // of a value between the products, 0: none
    // the last up row reads on into the down rows, which only their own type can take
    return takes(l.up_type, up_rows) && takes(l.down_type, s.n_in) &&
           (mmq::read_past_bytes(l.up_type, s.n_in) == 0 || l.up_type == l.down_type) && mmq::read_past_bytes(l.down_type, s.n_ff) <= l.tail &&
           ((!mmq::keeps_sums(l.down_type) && l.down_type != kMxfp8) || (cap > 0.0f && 32.0f * cap <= 65504.0f));   // both are in FP16
}

bool on_half(const ExpertShape& s) {
    return std::any_of(s.layers.begin(), s.layers.end(), [](const ExpertLayer& l) { return l.up_type == kMxfp8 || l.down_type == kMxfp8; });
}
/// A rounded launch's input, for `most` pairs.
size_t rounded_bytes(const ExpertShape& s, int most) {
    const int width = std::max(s.n_in, s.n_ff);
    return std::max(mmq::q8_bytes(most, width), on_half(s) ? static_cast<size_t>(most) * static_cast<size_t>(width) * 2 : 0);
}

class Products final : public ExpertProduct {
public:
    Products(const ExpertShape& s, ExpertActivation act, bool by_column, bool half_cores) : s_(s), act_(act), by_column_(by_column), half_cores_(half_cores) {}
    ~Products() override {
        for (void* p : owned_) backend::WeightMemory::instance().free(p);
        cudaFreeHost(items_h_);
        cudaFreeHost(tables_);
    }

    /// The buffers' bytes: the items, the hidden values, by_column's sums, the rounded rows, i at i.
    static std::array<size_t, 5> sizes(const ExpertShape& s, int most, int total, bool rounded, bool by_column) {
        return {static_cast<size_t>(total) * sizeof(mx::Item), static_cast<size_t>(most) * hidden_width(s, rounded) * 4, by_column ? by_column_sums(s.n_in) * 4 : 0,
                rounded ? rounded_bytes(s, most) : 0, rounded ? static_cast<size_t>(most) * 4 : 0};
    }
    static size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }

    bool open(int most, int total, bool rounded, uint8_t* at, std::string& err) {
        most_ = static_cast<size_t>(most);
        shared_ = at != nullptr;
        const std::array<size_t, 5> n = sizes(s_, most, total, rounded, by_column_);
        cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&items_h_), n[0], cudaHostAllocDefault);
        const auto take = [&](auto*& p, size_t bytes) {
            if (e != cudaSuccess || bytes == 0) return;
            void* got = at;
            if (shared_) at += aligned(bytes);
            else if ((e = backend::WeightMemory::instance().alloc(&got, bytes)) == cudaSuccess) owned_.push_back(got);
            p = static_cast<std::remove_reference_t<decltype(p)>>(got);
        };
        take(items_d_, n[0]), take(hidden_, n[1]), take(sums_, n[2]), take(rounded_, n[3]), take(same_, n[4]);
        if (rounded) {
            // a launch's tables: two pointers and a bound an expert and one more bound, two rows and a scale tail a pair
            const size_t parts = on_half(s_) ? 2 * sizeof(mx::Part) * (static_cast<size_t>(total) / mx::Part::kMostRows + static_cast<size_t>(s_.n_expert)) : 0;
            const size_t bytes = parts + static_cast<size_t>(total) * 12 + static_cast<size_t>(s_.n_expert) * (20 + 4 + 8);
            if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&tables_), bytes, cudaHostAllocMapped);
        }
        if (e != cudaSuccess) return err = std::string("the experts' buffers: ") + cudaGetErrorString(e), false;
        if (!rounded) return true;
        std::set<int> up, down;
        for (const ExpertLayer& l : s_.layers) {
            rounds_.push_back(layer_rounds(s_, l, act_, half_cores_));
            if (rounds_.back()) up.insert(l.up_type), down.insert(l.down_type);
        }
        for (const int t : up) mmq::load(t, up_rows(), true);
        for (const int t : down) mmq::load(t, s_.n_in, true);
        products_ = std::make_unique<mmq::Context>();
        return true;
    }

    void begin() override { n_items_ = 0, used_ = 0, stale_ |= shared_; }

    bool exact(cudaStream_t s, const Launch& l, std::string& err) override {
        const ExpertLayer& at = s_.layers[static_cast<size_t>(l.layer)];
        const bool fp4 = mxfp4(s_, at, act_);
        const std::vector<Work>& work = *l.work;
        std::vector<size_t> done(work.size(), 0);
        std::vector<int32_t> base(work.size(), 0);   // the expert's first pair among the work's
        for (size_t i = 1; i < work.size(); ++i) base[i] = base[i - 1] + static_cast<int32_t>(work[i - 1].pairs->size());
        const int first = n_items_;
        mx::Runs runs;
        for (const int len : {8, 4, 2, 1}) {
            int n = 0;
            for (size_t i = 0; i < work.size() && (len < 8 || fp4); ++i) {
                const std::vector<int32_t>& p = *work[i].pairs;
                for (; p.size() - done[i] >= static_cast<size_t>(len); done[i] += static_cast<size_t>(len), ++n)
                    for (size_t j = done[i]; j < done[i] + static_cast<size_t>(len); ++j)
                        items_h_[n_items_++] = {work[i].blob, p[j] / s_.n_used, l.packed ? base[i] + static_cast<int32_t>(j) : p[j]};
            }
            (len == 8 ? runs.n8 : len == 4 ? runs.n4 : len == 2 ? runs.n2 : runs.n1) = n;
        }
        if (!fp4) return row_experts(s, s_, at, act_, items_h_ + first, items_d_ + first, runs, l.x, hidden_, l.out, err);
        const cudaError_t e = cudaMemcpyAsync(items_d_ + first, items_h_ + first, static_cast<size_t>(n_items_ - first) * sizeof(mx::Item), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return err = std::string("the experts' items: ") + cudaGetErrorString(e), false;
        if (l.ram_form)
            return mx::mxfp4_hidden(s, items_d_ + first, runs, s_.n_in, s_.n_ff, act_.up_softcap, l.x, hidden_, err) &&
                   mxfp4_by_column(s, {s_.n_in, s_.n_ff}, items_d_ + first, runs.items(), at.down_at, hidden_, sums_, l.out, err);
        return mx::mxfp4_experts(s, items_d_ + first, runs, s_.n_in, s_.n_ff, act_.up_softcap, l.x, hidden_, l.out, err);
    }

    bool rounded(cudaStream_t s, const Launch& l, std::string& err) override {
        if (!rounds_[static_cast<size_t>(l.layer)]) return exact(s, l, err);
        const std::vector<Work>& work = *l.work;
        if (work.empty()) return true;
        if (std::exchange(stale_, false)) mmq::iota(same_, static_cast<int64_t>(most_), s);
        const size_t n = work.size();
        size_t pairs = 0, longest = 0;
        for (const Work& w : work) pairs += w.pairs->size(), longest = std::max(longest, w.pairs->size());
        used_ = (used_ + 7) / 8 * 8;
        auto** up = reinterpret_cast<const void**>(tables_ + used_);
        used_ += n * 16 + (n + 1) * 4 + pairs * 12;
        const void** down = up + n;
        auto* bounds = reinterpret_cast<int32_t*>(down + n);
        int32_t *from = bounds + n + 1, *to = from + pairs, *scales = to + pairs;
        const ExpertLayer& at = s_.layers[static_cast<size_t>(l.layer)];
        const size_t tail = scale_tail(at.up_type, at.down_type), scales_at = at.down_at + mmq::matrix_bytes(at.down_type, s_.n_in, s_.n_ff);
        const uint8_t* lowest = work[0].blob;
        for (const Work& w : work) lowest = std::min(lowest, w.blob);
        int32_t i = 0;
        for (size_t e = 0; e < n; ++e) {
            up[e] = work[e].blob + (s_.gated ? 0 : at.up_at);
            down[e] = work[e].blob + at.down_at;
            bounds[e] = i;
            for (const int32_t p : *work[e].pairs) from[i] = p / s_.n_used, to[i] = l.packed ? i : p, scales[i] = static_cast<int32_t>((work[e].blob - lowest) / 16), ++i;
        }
        bounds[n] = i;

        mmq::Product m;
        m.n = static_cast<int>(n);
        m.xq = rounded_;
        m.bounds = bounds;
        m.total_rows = static_cast<int64_t>(pairs), m.max_rows = static_cast<int64_t>(longest);
        m.type = at.up_type;
        m.w_rows = up_rows(), m.w_cols = s_.n_in, m.expert_bytes = at.down_at - (s_.gated ? 0 : at.up_at);
        m.w_ptrs = up;
        float* product = hidden_ + (s_.gated ? most_ * static_cast<size_t>(s_.n_ff) : 0);
        m.ids = same_, m.dst = product, m.ld_dst = up_rows();
        if (!run(s, m, l.x, from, err)) return false;
        if (s_.gated) {
            mmq::SwigluForm f;
            f.gate_softcap = act_.gate_softcap, f.up_softcap = act_.up_softcap;
            f.row_expert = scales, f.tail_stride = 16;
            mmq::swiglu(product, hidden_, m.total_rows, s_.n_ff, false, s, tail != 0 ? reinterpret_cast<const float*>(lowest + scales_at) : nullptr, nullptr, 0, f);
        } else if (!relu2_values(s, hidden_, m.total_rows * s_.n_ff, act_.up_softcap, err)) {
            return false;
        }
        m.type = at.down_type;
        m.w_rows = s_.n_in, m.w_cols = s_.n_ff, m.expert_bytes = at.bytes - at.down_at;
        m.w_ptrs = down;
        m.ids = to, m.dst = l.out, m.ld_dst = s_.n_in;
        return run(s, m, hidden_, nullptr, err);
    }

    /// MXFP4 rows with a capped activation have a product of their own.
    static bool mxfp4(const ExpertShape& s, const ExpertLayer& l, const ExpertActivation& a) {
        return !s.gated && a.up_softcap > 0.0f && l.up_type == kMxfp4 && l.down_type == kMxfp4;
    }

private:
    /// The product m of x's rows `from` (null: in order), first rounded.
    bool run(cudaStream_t s, const mmq::Product& m, const float* x, const int32_t* from, std::string& err) {
        const int cols = static_cast<int>(m.w_cols), rows = static_cast<int>(m.total_rows);
        if (m.type != kMxfp8) {
            mmq::quantize(x, from, rounded_, m.type, cols, cols, rows, s);
            products_->run(m, s);
            return true;
        }
        used_ = (used_ + 15) / 16 * 16;
        auto* parts = reinterpret_cast<mx::Part*>(tables_ + used_);
        const std::array<int, 3> of = mx::order_parts(m.w_ptrs, m.bounds, m.n, parts);
        used_ += static_cast<size_t>(of[0] + of[1] + of[2]) * sizeof(mx::Part);
        auto* half = static_cast<uint16_t*>(rounded_);
        return mx::to_half(s, x, from, half, rows, cols, err) &&
               mx::mxfp8_parts(s, parts, of[0], of[1], of[2], static_cast<int>(m.w_rows), cols, half, m.ids, m.dst, static_cast<int>(m.ld_dst), err);
    }
    int64_t up_rows() const { return s_.gated ? 2 * static_cast<int64_t>(s_.n_ff) : s_.n_ff; }

    const ExpertShape& s_;
    ExpertActivation act_;
    bool by_column_ = false, half_cores_ = false;
    size_t most_ = 0;
    mx::Item *items_h_ = nullptr, *items_d_ = nullptr;
    int n_items_ = 0;
    float* hidden_ = nullptr;     ///< the down product's input; behind it a gated rounded launch's gate and up products
    std::vector<bool> rounds_;    ///< by layer
    float* sums_ = nullptr;       ///< mxfp4_by_column's
    std::unique_ptr<mmq::Context> products_;
    void* rounded_ = nullptr;
    int32_t* same_ = nullptr;     ///< i at i
    std::vector<void*> owned_;    ///< device memory of its own
    bool shared_ = false;         ///< or none: others write into the buffers between two layers
    bool stale_ = true;           ///< same_ has yet to be written
    uint8_t* tables_ = nullptr;   ///< page-locked; the card reads them in place: a copy would wait behind the experts on their way up
    size_t used_ = 0;
};

}  // namespace

RowExperts::RowExperts(ExpertShape shape, ExpertActivation act, const char* who, bool half_cores) : act_(act), who_(who), half_cores_(half_cores) {
    shape_ = std::move(shape);
    const Mxfp4Shape down{shape_.n_in, shape_.n_ff};
    for (const ExpertLayer& l : shape_.layers) {
        const auto like = std::find_if(forms_.begin(), forms_.end(), [&](const auto& f) { return f != nullptr && f->is(down, l.down_at); });
        forms_.push_back(shape_.gated || l.down_type != kMxfp4 || !down.has_columns() ? nullptr : like != forms_.end() ? *like : std::make_shared<DownByColumn>(down, l.down_at));
    }
    by_column_ = down.has_columns() && down.n_in <= kMostByColumn && std::all_of(shape_.layers.begin(), shape_.layers.end(), [&](const ExpertLayer& l) { return Products::mxfp4(shape_, l, act_); });
}

bool RowExperts::rounds() const {
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return false;
    if (!mmq::built() || 10 * major + minor < mmq::kLeastCc) return false;
    int rounding = 0, slow = 0;   // layers; MXFP4 has quick FP32 products of its own
    for (const ExpertLayer& l : shape_.layers) {
        const bool rounds = layer_rounds(shape_, l, act_, half_cores_);
        rounding += rounds, slow += !rounds && !Products::mxfp4(shape_, l, act_);
    }
    static std::atomic<bool> said{false};
    if (slow > 0 && !said.exchange(true))
        log::warn(who_, "no int8 or FP16 product takes the experts of %d of the %zu layers on this card: a long prompt computes them in FP32, which is slow", slow, shape_.layers.size());
    return rounding > 0;
}

uint64_t RowExperts::bytes(int most, int total, bool rounded) const {
    uint64_t bytes = 0;
    for (const size_t n : Products::sizes(shape_, most, total, rounded, by_column_)) bytes += Products::aligned(n);
    return bytes;
}

std::unique_ptr<ExpertProduct> RowExperts::make(int most, int total, bool rounded, uint8_t* at, std::string& err) const {
    const float g = act_.gate_softcap, u = act_.up_softcap;
    if (shape_.gated ? (g > 0.0f) != (u > 0.0f) : g != 0.0f) return err = std::string(who_) + ": a gated expert has both soft caps or none, another none on a gate", nullptr;
    const auto reads = [](int type, int cols) {
        const int elems = backend::lowbit::block_elems(backend::quant_format_from_type(static_cast<uint16_t>(type)));
        return elems > 0 && cols % std::max(elems, 32) == 0;
    };
    for (const ExpertLayer& l : shape_.layers) {
        backend::common::cpu_rows_fast(backend::quant_format_from_type(static_cast<uint16_t>(l.up_type)), shape_.n_in);
        backend::common::cpu_rows_fast(backend::quant_format_from_type(static_cast<uint16_t>(l.down_type)), shape_.n_ff);
        if (!Products::mxfp4(shape_, l, act_)) {
            if (err = experts_refused(l.up_type, l.down_type, shape_.gated); !err.empty()) return err = std::string(who_) + ": experts' " + err, nullptr;
            if (!reads(l.up_type, shape_.n_in) || !reads(l.down_type, shape_.n_ff))
                return err = std::string(who_) + ": experts of types " + std::to_string(l.up_type) + " and " + std::to_string(l.down_type) + " in this size have no product on this card", nullptr;
        }
        const size_t one = static_cast<size_t>(shape_.n_ff * backend::common::cpu_detail::format_row_bytes(backend::quant_format_from_type(static_cast<uint16_t>(l.up_type)), shape_.n_in));
        if (l.up_at != (shape_.gated ? one : 0) || l.down_at != l.up_at + one) return err = std::string(who_) + ": an expert's matrices do not follow one another", nullptr;
        if (l.up_at % 16 != 0 || l.down_at % 16 != 0) return err = std::string(who_) + ": an expert's matrices are not on 16-byte boundaries", nullptr;
    }
    auto p = std::make_unique<Products>(shape_, act_, by_column_, half_cores_);
    return p->open(most, total, rounded, at, err) ? std::move(p) : nullptr;
}

bool RowExperts::on_cpu(const Host& h, std::string& err) const {
    constexpr int kRows = 256;
    const ExpertLayer& l = shape_.layers[static_cast<size_t>(h.layer)];
    const size_t k = static_cast<size_t>(shape_.n_used);
    thread_local std::vector<float> ones;
    ones.resize(kRows * k, 1.0f);
    backend::CpuExpertPlan p;
    p.n_embd = shape_.n_in, p.n_ff = shape_.n_ff, p.n_expert = shape_.n_expert;
    p.gate_up_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.up_type)), p.down_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.down_type));
    p.blobs = h.blobs;
    p.down_by_column = h.ram_form && ram_form(h.layer) != nullptr;
    p.scale_tail = scale_tail(l.up_type, l.down_type) != 0;
    p.gated = shape_.gated;
    if (shape_.gated) {
        p.gate_softcap = act_.gate_softcap, p.up_softcap = act_.up_softcap;
    } else {
        p.relu2_cap = act_.up_softcap;
    }
    p.flags = static_cast<uint32_t>(shape_.gated ? backend::ActivationKind::SwiGLU : backend::ActivationKind::ReLU2);
    for (int r = 0; r < h.rows; r += kRows) {
        const size_t at = static_cast<size_t>(r) * k;
        backend::CpuExpertArgs a;
        a.plan = &p;
        a.rows = std::min(kRows, h.rows - r);
        a.ids = h.ids + at;
        if (std::all_of(a.ids, a.ids + static_cast<size_t>(a.rows) * k, [](int32_t i) { return i < 0; })) continue;
        a.x = h.x + static_cast<size_t>(r) * static_cast<size_t>(shape_.n_in);
        a.slot_out = h.out + at * static_cast<size_t>(shape_.n_in);
        a.weights = ones.data();
        a.top_k = shape_.n_used;
        if (const backend::Result res = backend::common::run_cpu_expert(a, who_); !res.ok()) {
            err = "the CPU's experts: " + res.message;
            return false;
        }
    }
    return true;
}

}  // namespace basalt::oldgpu
