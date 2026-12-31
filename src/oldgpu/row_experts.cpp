// src/oldgpu/row_experts.cpp - see row_experts.hpp.
#include "oldgpu/row_experts.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/mxfp4_by_column.hpp"
#include "oldgpu/q4_by_column.hpp"
#include "oldgpu/prompt_host.hpp"
#include "oldgpu/rows.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <set>
#include <type_traits>
#include <utility>

namespace basalt::oldgpu {
namespace mmq = prefill::mmq;
namespace mx = backend::mx;

namespace {

constexpr int kMxfp4 = static_cast<int>(backend::QuantFormat::MXFP4), kMxfp8 = static_cast<int>(backend::QuantFormat::MXFP8);
constexpr int kQ4_0 = static_cast<int>(backend::QuantFormat::Q4_0);

constexpr int kBeside = 1024;   ///< pairs of a layer the CPU computes beside the link, at most

/// Device bytes of a gated expert's values between the CPU's two products.
size_t beside_hidden_bytes(const ExpertShape& s, size_t most) { return s.gated ? std::min(most, static_cast<size_t>(kBeside)) * static_cast<size_t>(s.n_ff) * 4 : 0; }

/// Floats between the products for each pair.
size_t hidden_width(const ExpertShape& s, bool rounded) { return static_cast<size_t>(s.n_ff) * (s.gated && rounded ? 3 : 1); }

/// Whether a layer's long chunks take the rounded products. Its types and sizes and what all cards have decide, so every
/// card does the same.
bool layer_rounds(const ExpertShape& s, const ExpertLayer& l, const ExpertActivation& a, bool half_cores) {
    const auto takes = [&](int type, int64_t rows) { return type == kMxfp8 ? half_cores : mmq::fits(type, rows); };
    const int64_t up_rows = static_cast<int64_t>(s.n_ff) * (s.gated && !l.mixed() ? 2 : 1);
    // gate rows of another type are a product of their own, in integers beside integers
    if (l.mixed() && (l.gate() == kMxfp8 || l.up_type == kMxfp8 || !mmq::fits(l.gate(), up_rows) || mmq::read_past_bytes(l.gate(), s.n_in) != 0)) return false;
    // of a value between the products, 0: none. Hard limits bound it by their product; GELU has no bound.
    const float cap = a.gate_max > 0.0f ? a.gate_max * a.up_limit : a.gelu ? 0.0f : a.up_softcap * (s.gated ? a.gate_softcap : a.up_softcap);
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

/// A chunk's rows as a layer's first products take them, rounded once for all the pairs they are in (Launch::rows): `total`
/// pairs are total / n_used rows. Nothing where no layer's first product takes rows of 8 bits.
size_t once_bytes(const ExpertShape& s, int total) {
    const bool any = std::any_of(s.layers.begin(), s.layers.end(), [](const ExpertLayer& l) { return l.gate() != kMxfp8; });
    return any ? mmq::q8_bytes(total / s.n_used, s.n_in) : 0;
}

/// A layer's rounded launches' tables, for `total` pairs in launches of `n_expert` experts together: two rows and a scale tail a
/// pair, two pointers (three where gate and up rows have two types) and a bound an expert, one more bound a launch (4 bytes,
/// and no launch is without an expert), and what a launch leaves unused: up to 4 bytes before the next one's pointers, or up
/// to 12 before its MXFP8 parts, which begin at a multiple of 16 and end at one.
size_t table_bytes(const ExpertShape& s, int total) {
    const size_t second = std::any_of(s.layers.begin(), s.layers.end(), [](const ExpertLayer& l) { return l.mixed(); }) ? sizeof(void*) : 0;
    const size_t parts = on_half(s) ? 2 * sizeof(mx::Part) * (static_cast<size_t>(total) / mx::Part::kMostRows + static_cast<size_t>(s.n_expert)) : 0;
    return parts + static_cast<size_t>(total) * 12 + static_cast<size_t>(s.n_expert) * (20 + second + 4 + (on_half(s) ? 12 : 4));
}
size_t card_table_bytes(const ExpertShape& s, int most, int total) { return (table_bytes(s, total) + 15) / 16 * 16 + std::min(static_cast<size_t>(most), static_cast<size_t>(kBeside)) * 4; }

class Products final : public ExpertProduct {
public:
    Products(const ExpertShape& s, ExpertActivation act, bool by_column, bool half_cores) : s_(s), act_(act), by_column_(by_column), half_cores_(half_cores) {}
    ~Products() override {
        if (own_ != nullptr) (void) cudaStreamSynchronize(own_), (void) cudaStreamDestroy(own_);
        for (void* p : owned_) backend::WeightMemory::instance().free(p);
        cudaFreeHost(items_h_);
        cudaFreeHost(tables_);
        for (const cudaEvent_t e : {ready_, landed_})
            if (e != nullptr) (void) cudaEventDestroy(e);
        for (void* p : {static_cast<void*>(b_from_), static_cast<void*>(b_pair_), b_xq_, static_cast<void*>(b_prod_), static_cast<void*>(b_out_)}) cudaFreeHost(p);
    }

    /// The buffers' bytes: the items, the hidden values, by_column's sums, the rounded rows, i at i, the hidden values of the CPU's pairs,
    /// the tables, a chunk's rows rounded once.
    static std::array<size_t, 8> sizes(const ExpertShape& s, int most, int total, bool rounded, bool by_column) {
        return {static_cast<size_t>(total) * sizeof(mx::Item), static_cast<size_t>(most) * hidden_width(s, rounded) * 4, by_column ? by_column_sums(s.n_in) * 4 : 0,
                rounded ? rounded_bytes(s, most) : 0, rounded ? static_cast<size_t>(most) * 4 : 0,
                rounded ? beside_hidden_bytes(s, static_cast<size_t>(most)) : 0, rounded ? card_table_bytes(s, most, total) : 0, rounded ? once_bytes(s, total) : 0};
    }
    static size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }

    bool open(int most, int total, bool rounded, uint8_t* at, std::string& err) {
        most_ = static_cast<size_t>(most);
        shared_ = at != nullptr;
        const std::array<size_t, 8> n = sizes(s_, most, total, rounded, by_column_);
        once_rows_ = total / s_.n_used;
        cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&items_h_), n[0], cudaHostAllocDefault);
        const auto take = [&](auto*& p, size_t bytes) {
            if (e != cudaSuccess || bytes == 0) return;
            void* got = at;
            if (shared_) at += aligned(bytes);
            else if ((e = backend::WeightMemory::instance().alloc(&got, bytes)) == cudaSuccess) owned_.push_back(got);
            p = static_cast<std::remove_reference_t<decltype(p)>>(got);
        };
        take(items_d_, n[0]), take(hidden_, n[1]), take(sums_, n[2]), take(rounded_, n[3]), take(same_, n[4]), take(b_hidden_, n[5]), take(tables_card_, n[6]), take(once_, n[7]);
        if (rounded) {
            const size_t bytes = table_room_ = table_bytes(s_, total);
            if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&tables_), bytes, cudaHostAllocMapped);
            b_from_card_ = reinterpret_cast<int32_t*>(tables_card_ + (bytes + 15) / 16 * 16);
        }
        if (e != cudaSuccess) return err = std::string("the experts' buffers: ") + cudaGetErrorString(e), false;
        if (!rounded) return true;
        std::set<std::pair<int, int64_t>> up;   // with the rows
        std::set<int> down;
        for (const ExpertLayer& l : s_.layers) {
            rounds_.push_back(layer_rounds(s_, l, act_, half_cores_));
            if (rounds_.back()) up.emplace(l.gate(), first_rows(l)), up.emplace(l.up_type, first_rows(l)), down.insert(l.down_type);
        }
        for (const auto& [t, rows] : up) mmq::load(t, rows, true);
        for (const int t : down) mmq::load(t, s_.n_in, true);
        products_ = std::make_unique<mmq::Context>();
        return open_beside(err);
    }

    void begin() override { n_items_ = 0, used_ = 0, stale_ |= shared_, once_of_ = nullptr; }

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
        if (!fp4 && !l.ram_form) return row_experts(s, s_, at, act_, items_h_ + first, items_d_ + first, runs, l.x, hidden_, l.out, err);
        if (!fp4)   // by columns, and Q4_0: RowExperts lets no other type lie so on a card
            return row_hidden(s, s_, at, act_, items_h_ + first, items_d_ + first, runs, l.x, hidden_, err) &&
                   q4_0_by_column(s, {s_.n_in, s_.n_ff}, items_h_ + first, items_d_ + first, runs.items(), at.down_at, hidden_, sums_, l.out, err);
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
        const size_t first = used_;
        const ExpertLayer& at = s_.layers[static_cast<size_t>(l.layer)];
        const bool mixed = at.mixed();
        auto** up = reinterpret_cast<const void**>(tables_ + used_);
        used_ += n * (mixed ? 24 : 16) + (n + 1) * 4 + pairs * 12;
        if (used_ > table_room_) return err = "internal: a layer's launches have more experts or pairs than their tables were counted for", false;
        const void **down = up + n, **second = down + n;   // the up rows behind gate rows of another type
        auto* bounds = reinterpret_cast<int32_t*>(second + (mixed ? n : 0));
        int32_t *from = bounds + n + 1, *to = from + pairs, *scales = to + pairs;
        const size_t tail = scale_tail(at.up_type, at.down_type), scales_at = at.down_at + mmq::matrix_bytes(at.down_type, s_.n_in, s_.n_ff);
        const uint8_t* lowest = work[0].blob;
        for (const Work& w : work) lowest = std::min(lowest, w.blob);
        int32_t i = 0;
        for (size_t e = 0; e < n; ++e) {
            up[e] = work[e].blob + (s_.gated ? 0 : at.up_at);
            down[e] = work[e].blob + at.down_at;
            if (mixed) second[e] = work[e].blob + at.up_at;
            bounds[e] = i;
            for (const int32_t p : *work[e].pairs) from[i] = p / s_.n_used, to[i] = l.packed ? i : p, scales[i] = static_cast<int32_t>((work[e].blob - lowest) / 16), ++i;
        }
        bounds[n] = i;
        fetch(tables_ + first, tables_card_ + first, used_ - first, s);
        up = on_card(up), down = on_card(down), second = on_card(second), bounds = on_card(bounds), from = on_card(from), to = on_card(to), scales = on_card(scales);

        mmq::Product m;
        m.n = static_cast<int>(n);
        m.xq = rounded_;
        m.bounds = bounds;
        m.total_rows = static_cast<int64_t>(pairs), m.max_rows = static_cast<int64_t>(longest);
        m.type = at.gate();
        m.w_rows = first_rows(at), m.w_cols = s_.n_in, m.expert_bytes = (mixed ? at.up_at : at.down_at) - (s_.gated ? 0 : at.up_at);
        m.w_ptrs = up;
        float* product = hidden_ + (s_.gated ? most_ * static_cast<size_t>(s_.n_ff) : 0);
        m.ids = same_, m.dst = product, m.ld_dst = up_rows();
        // rows that are in several of the layer's pairs: rounded once, here, and a launch copies its pairs' rows from there
        if (l.rows > 0 && l.rows <= once_rows_ && once_ != nullptr && m.type != kMxfp8 && once_of_ != l.x) {
            mmq::quantize(l.x, nullptr, once_, m.type, s_.n_in, s_.n_in, l.rows, s);
            once_of_ = l.x, once_n_ = l.rows, once_layout_ = mmq::activation_layout(m.type);
        }
        if (!run(s, m, l.x, from, err)) return false;
        if (mixed) {
            const bool as_rounded = mmq::activation_layout(at.up_type) == mmq::activation_layout(at.gate());
            m.type = at.up_type, m.expert_bytes = at.down_at - at.up_at, m.w_ptrs = second, m.dst = product + s_.n_ff;
            if (!run(s, m, as_rounded ? nullptr : l.x, from, err)) return false;
        }
        if (s_.gated) {
            mmq::SwigluForm f;
            f.gate_softcap = act_.gate_softcap, f.up_softcap = act_.up_softcap;
            f.row_expert = scales, f.tail_stride = 16;
            if (!act_.first_forms()) {
                if (!gated_values(s, product, hidden_, m.total_rows, s_.n_ff, act_, err)) return false;
            } else
                mmq::swiglu(product, hidden_, m.total_rows, s_.n_ff, false, s, tail != 0 ? reinterpret_cast<const float*>(lowest + scales_at) : nullptr, nullptr, 0, f);
        } else if (!relu2_rounded(at) && !relu2_values(s, hidden_, m.total_rows * s_.n_ff, act_.up_softcap, err)) {
            return false;
        }
        m.type = at.down_type;
        m.w_rows = s_.n_in, m.w_cols = s_.n_ff, m.expert_bytes = at.bytes - at.down_at;
        m.w_ptrs = down;
        m.ids = to, m.dst = l.out, m.ld_dst = s_.n_in;
        return run(s, m, hidden_, nullptr, err, relu2_rounded(at));
    }

    int beside_pairs(int layer) const override { return beside_[static_cast<size_t>(layer)] ? static_cast<int>(b_most_) : 0; }

    bool beside_begin(cudaStream_t s, const Launch& l, std::string& err) override {
        const ExpertLayer& at = s_.layers[static_cast<size_t>(l.layer)];
        // the last layer's results are on the card: the tables may be written again
        if (!good(cudaStreamSynchronize(own_), err)) return false;
        b_work_.clear();
        int n = 0;
        for (const Work& w : *l.work) {
            b_work_.push_back({w.blob, n, static_cast<int>(w.pairs->size())});
            for (const int32_t p : *w.pairs) b_from_[n] = p / s_.n_used, b_pair_[n] = p, ++n;
        }
        b_layer_ = l.layer, b_total_ = n, b_to_ = l.out, b_columns_ = l.ram_form;
        if (!good(cudaEventRecord(ready_, s), err) || !good(cudaStreamWaitEvent(own_, ready_, 0), err)) return false;
        fetch(b_from_, b_from_card_, static_cast<size_t>(n) * 4, own_);
        mmq::quantize(l.x, b_from_card_, b_xq_, at.up_type, s_.n_in, s_.n_in, n, own_);
        return true;
    }

    bool beside_end(cudaStream_t s, double& cpu_us, double& steps_us, std::string& err) override {
        namespace host = prompt_host;
        using Clock = std::chrono::steady_clock;
        const auto since = [](Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); };
        const ExpertLayer& at = s_.layers[static_cast<size_t>(b_layer_)];
        const int64_t n = b_total_, stride = n * host::kBlockBytes;
        const auto step = [&] {   // the card's
            const auto t0 = Clock::now();
            const bool ok = good(cudaStreamSynchronize(own_), err);
            steps_us += since(t0);
            return ok;
        };
        const auto products = [&](bool down) {
            const auto t0 = Clock::now();
            const auto fmt = backend::quant_format_from_type(static_cast<uint16_t>(down ? at.down_type : at.up_type));
            const auto gate = backend::quant_format_from_type(static_cast<uint16_t>(at.gate()));
            backend::common::run_cpu_tasks(0, static_cast<int>(b_work_.size()), [&](int i) {
                const Held& w = b_work_[static_cast<size_t>(i)];
                std::vector<const uint8_t*> rows(static_cast<size_t>(w.count));
                std::vector<float*> to(static_cast<size_t>(w.count));
                for (int r = 0; r < w.count; ++r) {
                    rows[static_cast<size_t>(r)] = static_cast<const uint8_t*>(b_xq_) + static_cast<int64_t>(w.from + r) * host::kBlockBytes;
                    to[static_cast<size_t>(r)] = down ? b_out_ + static_cast<int64_t>(w.from + r) * s_.n_in : b_prod_ + static_cast<int64_t>(w.from + r) * up_rows();
                }
                if (down && b_columns_) (void) host::products_columns(fmt, w.blob + at.down_at, s_.n_in, s_.n_ff, rows.data(), stride, w.count, to.data());
                else if (down) (void) host::products(fmt, w.blob + at.down_at, s_.n_in, s_.n_ff, rows.data(), stride, w.count, to.data());
                else if (!at.mixed()) (void) host::products(fmt, w.blob + (s_.gated ? 0 : at.up_at), up_rows(), s_.n_in, rows.data(), stride, w.count, to.data());
                else {
                    (void) host::products(gate, w.blob, s_.n_ff, s_.n_in, rows.data(), stride, w.count, to.data());
                    for (float*& y : to) y += s_.n_ff;
                    (void) host::products(fmt, w.blob + at.up_at, s_.n_ff, s_.n_in, rows.data(), stride, w.count, to.data());
                }
            });
            cpu_us += since(t0);
        };
        if (!step()) return false;
        products(false);
        const float* hidden = b_prod_;
        if (s_.gated) {
            mmq::SwigluForm f;
            f.gate_softcap = act_.gate_softcap, f.up_softcap = act_.up_softcap;
            if (!act_.first_forms()) {
                if (!gated_values(own_, b_prod_, b_hidden_, n, s_.n_ff, act_, err)) return false;
            } else
                mmq::swiglu(b_prod_, b_hidden_, n, s_.n_ff, false, own_, nullptr, nullptr, 0, f);
            hidden = b_hidden_;
        } else if (!relu2_rounded(at) && !relu2_values(own_, b_prod_, n * s_.n_ff, act_.up_softcap, err)) {
            return false;
        }
        mmq::quantize(hidden, nullptr, b_xq_, at.down_type, s_.n_ff, s_.n_ff, n, own_, nullptr, relu2_rounded(at));
        if (!step()) return false;
        products(true);
        land_rows(b_out_, b_to_, b_pair_, static_cast<int>(n), s_.n_in, own_);
        return good(cudaEventRecord(landed_, own_), err) && good(cudaStreamWaitEvent(s, landed_, 0), err);
    }

    /// MXFP4 rows with a capped activation have a product of their own.
    static bool mxfp4(const ExpertShape& s, const ExpertLayer& l, const ExpertActivation& a) {
        return !s.gated && a.up_softcap > 0.0f && l.up_type == kMxfp4 && l.down_type == kMxfp4;
    }

private:
    /// Whether the kernel that rounds a layer's hidden rows also takes their squared relu, and no kernel before it.
    bool relu2_rounded(const ExpertLayer& at) const { return !s_.gated && !(act_.up_softcap > 0.0f) && at.down_type != kMxfp8; }

    /// The product m of x's rows `from` (null: in order), first rounded, `relu2`: as max(x, 0)^2; x null: as the product
    /// before it had them.
    bool run(cudaStream_t s, const mmq::Product& m, const float* x, const int32_t* from, std::string& err, bool relu2 = false) {
        const int cols = static_cast<int>(m.w_cols), rows = static_cast<int>(m.total_rows);
        if (m.type != kMxfp8) {
            const bool once = x != nullptr && x == once_of_ && from != nullptr && mmq::activation_layout(m.type) == once_layout_;
            if (once) mmq::gather_q8(once_, once_n_, from, rounded_, rows, cols, s);
            else if (x != nullptr) mmq::quantize(x, from, rounded_, m.type, cols, cols, rows, s, nullptr, relu2);
            products_->run(m, s);
            return true;
        }
        used_ = (used_ + 15) / 16 * 16;
        auto* parts = reinterpret_cast<mx::Part*>(tables_ + used_);
        size_t most = 0;
        for (int e = 0; e < m.n; ++e) most += static_cast<size_t>(in_host(m.bounds)[e + 1] - in_host(m.bounds)[e] + mx::Part::kMostRows - 1) / mx::Part::kMostRows;
        if (used_ + most * sizeof(mx::Part) > table_room_) return err = "internal: a layer's launches have more MXFP8 parts than their tables were counted for", false;
        const std::array<int, 3> of = mx::order_parts(in_host(m.w_ptrs), in_host(m.bounds), m.n, parts);
        const size_t bytes = static_cast<size_t>(of[0] + of[1] + of[2]) * sizeof(mx::Part);
        fetch(tables_ + used_, tables_card_ + used_, (bytes + 3) / 4 * 4, s);
        used_ += bytes;
        auto* half = static_cast<uint16_t*>(rounded_);
        return mx::to_half(s, x, from, half, rows, cols, err) &&
               mx::mxfp8_parts(s, on_card(parts), of[0], of[1], of[2], static_cast<int>(m.w_rows), cols, half, m.ids, m.dst, static_cast<int>(m.ld_dst), err);
    }
    /// Rows of a layer's first product: the gate and the up rows together, where they have one type.
    int64_t first_rows(const ExpertLayer& l) const { return l.mixed() ? s_.n_ff : up_rows(); }
    int64_t up_rows() const { return s_.gated ? 2 * static_cast<int64_t>(s_.n_ff) : s_.n_ff; }
    /// A table's copy on the card, and back.
    template <class T>
    T* on_card(T* host) const { return reinterpret_cast<T*>(tables_card_ + (reinterpret_cast<const uint8_t*>(host) - tables_)); }
    template <class T>
    T* in_host(T* card) const { return reinterpret_cast<T*>(tables_ + (reinterpret_cast<const uint8_t*>(card) - tables_card_)); }

    static bool good(cudaError_t e, std::string& err) {
        return e == cudaSuccess || (err = std::string("experts beside the link: ") + cudaGetErrorString(e), false);
    }
    /// What beside_begin and beside_end need, where the CPU has the products of a rounding layer's types. The card reads
    /// and writes the page-locked buffers in place: a copy would wait behind the experts on their way up.
    bool open_beside(std::string& err) {
        const auto covers = [](int type) { return prompt_host::covers(backend::quant_format_from_type(static_cast<uint16_t>(type))); };
        for (size_t l = 0; l < s_.layers.size(); ++l) {   // the input is rounded once for the CPU
            const ExpertLayer& at = s_.layers[l];
            beside_.push_back(rounds_[l] && covers(at.gate()) && covers(at.up_type) && covers(at.down_type) && mmq::activation_layout(at.gate()) == mmq::activation_layout(at.up_type));
        }
        if (std::find(beside_.begin(), beside_.end(), true) == beside_.end()) return true;
        b_most_ = std::min(most_, static_cast<size_t>(kBeside));
        const auto host = [&](auto*& p, size_t bytes) { return good(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocMapped), err); };
        return good(cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking), err) && good(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming), err) &&
               good(cudaEventCreateWithFlags(&landed_, cudaEventDisableTiming), err) && host(b_from_, b_most_ * 4) && host(b_pair_, b_most_ * 4) &&
               host(b_xq_, mmq::q8_bytes(static_cast<int64_t>(b_most_), std::max(s_.n_in, s_.n_ff))) &&
               host(b_prod_, b_most_ * static_cast<size_t>(up_rows()) * 4) && host(b_out_, b_most_ * static_cast<size_t>(s_.n_in) * 4);
    }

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
    void* once_ = nullptr;             ///< once_n_ rows of once_of_ as a first product of once_layout_ takes them; null: no layer has such
    const float* once_of_ = nullptr;   ///< null: none since begin()
    int once_rows_ = 0, once_n_ = 0, once_layout_ = 0;
    int32_t* same_ = nullptr;     ///< i at i
    std::vector<void*> owned_;    ///< device memory of its own
    bool shared_ = false;         ///< or none: others write into the buffers between two layers
    bool stale_ = true;           ///< same_ has yet to be written
    uint8_t* tables_ = nullptr;   ///< page-locked: the host writes a launch's tables there, and a kernel brings them over (fetch)
    uint8_t* tables_card_ = nullptr;   ///< where the products read them: in host memory every block of a product waited for the link
    int32_t* b_from_card_ = nullptr;   ///< b_from_ there
    size_t used_ = 0, table_room_ = 0;   ///< bytes of the tables written since begin(), and how many there are
    // the experts the CPU computes beside the link
    struct Held {
        const uint8_t* blob;      ///< in host memory
        int from, count;          ///< its pairs among the layer's
    };
    std::vector<bool> beside_;    ///< by layer
    size_t b_most_ = 0;
    cudaStream_t own_ = nullptr;
    cudaEvent_t ready_ = nullptr, landed_ = nullptr;
    int32_t *b_from_ = nullptr, *b_pair_ = nullptr;   ///< page-locked, as all but b_hidden_: a pair's row, and the pair
    void* b_xq_ = nullptr;        ///< a product's rows as the card rounded them
    float *b_prod_ = nullptr, *b_out_ = nullptr, *b_hidden_ = nullptr;   ///< the first products, the second, and a gated expert's values between
    std::vector<Held> b_work_;
    int b_layer_ = 0, b_total_ = 0;
    bool b_columns_ = false;      ///< they lie in RAM's form: the down matrix by columns
    float* b_to_ = nullptr;
};

}  // namespace

RowExperts::RowExperts(ExpertShape shape, ExpertActivation act, const char* who, bool half_cores) : act_(act), who_(who), half_cores_(half_cores) {
    shape_ = std::move(shape);
    for (const ExpertLayer& l : shape_.layers) {   // behind a squared ReLU most hidden values are zero
        const DownShape down{l.down_type, shape_.n_in, shape_.n_ff};
        const auto like = std::find_if(forms_.begin(), forms_.end(), [&](const auto& f) { return f != nullptr && f->is(down, l.down_at); });
        // Q4_0 by columns only for a run without tensor cores: with them a long prompt's products are so quick that turning
        // the experts to rows for them and back cost more of a prompt than the tokens' gain was worth (on an RTX 3070 with
        // an RTX 2070 SUPER: 2,048 tokens read in 782 ms against 734 ms)
        const bool turned = l.down_type != kQ4_0 || !half_cores_;
        forms_.push_back(shape_.gated || !turned || !down.has_columns() ? nullptr : like != forms_.end() ? *like : std::make_shared<DownByColumn>(down, l.down_at));
    }
    // a card keeps its experts so too where it has the product for every layer's
    by_column_ = shape_.n_ff <= kMostByColumn;
    for (size_t l = 0; l < shape_.layers.size(); ++l)
        by_column_ = by_column_ && forms_[l] != nullptr && (Products::mxfp4(shape_, shape_.layers[l], act_) || shape_.layers[l].down_type == kQ4_0);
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
    if (!act_.first_forms()) {
        const bool limits = act_.gate_max > 0.0f || act_.up_limit > 0.0f;
        if (!shape_.gated || g > 0.0f || u > 0.0f || (limits && act_.gelu) || (limits && !(act_.gate_max > 0.0f && act_.up_limit > 0.0f)))
            return err = std::string(who_) + ": hard limits or GELU are a gated expert's, one of them alone, both limits, without soft caps", nullptr;
        for (const ExpertLayer& l : shape_.layers)
            if (scale_tail(l.up_type, l.down_type) != 0) return err = std::string(who_) + ": experts with a tail of scales have no hard limits and no GELU here", nullptr;
    }
    const auto reads = [](int type, int cols) {
        const int elems = backend::lowbit::block_elems(backend::quant_format_from_type(static_cast<uint16_t>(type)));
        return elems > 0 && cols % std::max(elems, 32) == 0;
    };
    for (const ExpertLayer& l : shape_.layers) {
        for (const int t : {l.gate(), l.up_type}) backend::common::cpu_rows_fast(backend::quant_format_from_type(static_cast<uint16_t>(t)), shape_.n_in);
        backend::common::cpu_rows_fast(backend::quant_format_from_type(static_cast<uint16_t>(l.down_type)), shape_.n_ff);
        if (!Products::mxfp4(shape_, l, act_)) {
            if (err = experts_refused(l.up_type, l.down_type, shape_.gated, l.gate_type); !err.empty()) return err = std::string(who_) + ": experts' " + err, nullptr;
            if (!reads(l.gate(), shape_.n_in) || !reads(l.up_type, shape_.n_in) || !reads(l.down_type, shape_.n_ff))
                return err = std::string(who_) + ": experts of types " + std::to_string(l.up_type) + " and " + std::to_string(l.down_type) + " in this size have no product on this card", nullptr;
        }
        const auto matrix = [&](int type) { return static_cast<size_t>(shape_.n_ff * backend::common::cpu_detail::format_row_bytes(backend::quant_format_from_type(static_cast<uint16_t>(type)), shape_.n_in)); };
        if (l.up_at != (shape_.gated ? matrix(l.gate()) : 0) || l.down_at != l.up_at + matrix(l.up_type)) return err = std::string(who_) + ": an expert's matrices do not follow one another", nullptr;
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
    p.gate_up_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.up_type)), p.gate_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.gate())), p.down_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.down_type));
    p.blobs = h.blobs;
    p.down_by_column = h.ram_form && ram_form(h.layer) != nullptr;
    p.scale_tail = scale_tail(l.up_type, l.down_type) != 0;
    p.gated = shape_.gated;
    if (shape_.gated) {
        p.gate_softcap = act_.gate_softcap, p.up_softcap = act_.up_softcap;
        p.gate_max = act_.gate_max, p.up_limit = act_.up_limit, p.gelu_tanh = act_.gelu;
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
