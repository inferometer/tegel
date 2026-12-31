// src/models/qwen4exp/backend_ext_qsa_host.cpp - host scalar reference for the Qwen4 old-GPU QSA extension ops.
//
// Mirrors the arithmetic and validation of backend_ext_qsa.cu (shared backend_ext_math.cuh helpers), with
// independent straightforward implementations: indexer append/pooling/rotations, block-score + top-k cell
// selection, and selected-cell GQA attention over paged F16 / INT8 KV including the append step.  No CUDA calls;
// pointers in the ABI structs are host pointers here.
#include "basalt/models/qwen4exp/backend_ext_host.hpp"

#include "models/qwen4exp/backend_ext_math.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::backend_ext::host {
namespace {

using backend::Result;
using math::abs_f32;
using math::clamp_half_finite;
using math::f32_to_fp16;
using math::finite_f32;
using math::fp16_bits_to_f32;
using math::max_f32;
using math::order_key;
using math::max_magnitude;
using math::q8_group_code;
using math::q8_group_quant;
using math::rope_neox_pair;
using math::rsqrt_f32;

Result fail(std::string msg) { return backend::error(std::move(msg)); }
Result refused(std::string msg) { return backend::refused(std::move(msg)); }

bool valid_eps_nonneg(float eps) { return finite_f32(eps) && eps >= 0.0f; }
bool valid_eps_positive(float eps) { return finite_f32(eps) && eps > 0.0f; }

bool validate_index_shape(const QsaShape& s, std::string& why) {
    if (s.idx_dim <= 0) { why = "idx_dim must be positive"; return false; }
    if (s.idx_block < 2) { why = "idx_block must be >= 2"; return false; }
    if (s.n_rot <= 0 || (s.n_rot & 1) != 0 || s.n_rot > s.idx_dim) {
        why = "n_rot must be positive, even and <= idx_dim";
        return false;
    }
    return true;
}

bool validate_select_shape(const QsaShape& s, std::string& why) {
    if (s.idx_dim <= 0) { why = "idx_dim must be positive"; return false; }
    if (s.idx_n_head <= 0) { why = "idx_n_head must be positive"; return false; }
    if (s.idx_block < 2) { why = "idx_block must be >= 2"; return false; }
    if (s.idx_top_k <= 0) { why = "idx_top_k must be positive"; return false; }
    return true;
}

bool validate_attn_geometry(const QsaShape& s, QsaKvMode mode, std::string& why) {
    if (s.n_head <= 0 || s.n_head_kv <= 0) { why = "n_head and n_head_kv must be positive"; return false; }
    if (s.n_head % s.n_head_kv != 0) { why = "n_head must be a multiple of n_head_kv"; return false; }
    if (s.head_dim <= 0 || (s.head_dim % 4) != 0) { why = "head_dim must be positive and a multiple of 4"; return false; }
    if (s.page_size <= 0) { why = "page_size must be positive"; return false; }
    if (mode == QsaKvMode::INT8 && (s.head_dim % 64) != 0) {
        why = "INT8 KV requires head_dim to be a multiple of 64 (KV_Q8_GROUP)";
        return false;
    }
    return true;
}

// ---- indexer append -------------------------------------------------------------------------------------------

}  // namespace

Result qsa_index_append(const QsaIndexPlan& plan, const QsaIndexArgs& a) {
    std::string why;
    if (!validate_index_shape(plan.shape, why)) return fail("qwen4exp host qsa_index_append: " + why);
    if (!valid_eps_positive(plan.eps)) return fail("qwen4exp host qsa_index_append: eps must be finite and > 0");
    const QsaIndexerBuffers& b = a.buffers;
    if (b.max_cells <= 0) return fail("qwen4exp host qsa_index_append: max_cells must be positive");
    if (b.pooled_stride < plan.shape.idx_dim)
        return fail("qwen4exp host qsa_index_append: pooled_stride must be >= idx_dim");
    if (a.pos_base < 0) return fail("qwen4exp host qsa_index_append: pos_base must be >= 0");
    if (static_cast<int64_t>(a.pos_base) + b.max_cells > std::numeric_limits<int32_t>::max())
        return fail("qwen4exp host qsa_index_append: pos_base + max_cells overflows int32");
    if (a.rows < 0) return fail("qwen4exp host qsa_index_append: negative rows");
    if (a.rows == 0) return {};
    if (a.raw_k == nullptr || plan.idx_k_norm == nullptr || a.cos_tab == nullptr || a.sin_tab == nullptr)
        return fail("qwen4exp host qsa_index_append: null raw_k/idx_k_norm/cos_tab/sin_tab");
    if (b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr)
        return fail("qwen4exp host qsa_index_append: null tail/dead/pooled/block_pos");

    const int64_t D = plan.shape.idx_dim;
    const int64_t R = plan.shape.idx_block;
    const int64_t half = plan.shape.n_rot / 2;
    const int64_t ps = b.pooled_stride;
    const float inv_r = 1.0f / static_cast<float>(R);

    auto rounded_raw = [&](int64_t row, int64_t d) -> float {
        return fp16_bits_to_f32(f32_to_fp16(a.raw_k[row * D + d]));
    };
    std::vector<float> mean(static_cast<size_t>(D));
    std::vector<float> values(static_cast<size_t>(D));

    for (int64_t row = 0; row < a.rows; ++row) {
        const int64_t cell = a.pos_dev != nullptr ? static_cast<int64_t>(a.pos_dev[row]) : row;
        if (cell < 0 || cell >= b.max_cells) continue;  // defensive skip, matching the device kernels
        const int64_t slot = cell % R;
        if (slot < R - 1) {
            for (int64_t d = 0; d < D; ++d) b.tail[slot * D + d] = rounded_raw(row, d);
        }
        const bool first = (cell == 0);
        const bool complete = (slot == R - 1);
        if (!first && !complete) continue;

        if (first) {
            for (int64_t d = 0; d < D; ++d) {
                const float incoming = rounded_raw(row, d);
                float sum = incoming;
                for (int64_t j = 1; j < R; ++j) sum += incoming;
                mean[static_cast<size_t>(d)] = sum * inv_r;
            }
        } else {
            for (int64_t d = 0; d < D; ++d) {
                float sum = 0.0f;
                for (int64_t j = 0; j < R - 1; ++j) sum += b.tail[j * D + d];
                sum += rounded_raw(row, d);
                mean[static_cast<size_t>(d)] = sum * inv_r;
            }
        }
        float ss = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
            const float m = mean[static_cast<size_t>(d)];
            ss += m * m;
        }
        const float scale = rsqrt_f32(ss / static_cast<float>(D) + plan.eps);
        for (int64_t d = 0; d < D; ++d)
            values[static_cast<size_t>(d)] = (scale * mean[static_cast<size_t>(d)]) * plan.idx_k_norm[d];

        const int64_t block = complete ? cell / R : 0;
        const int64_t rot_pos = complete ? static_cast<int64_t>(a.pos_base) + block * R : 0;
        for (int64_t i = 0; i < half; ++i) {
            const float c = a.cos_tab[rot_pos * half + i];
            const float s = a.sin_tab[rot_pos * half + i];
            float oa = 0.0f, ob = 0.0f;
            rope_neox_pair(values[static_cast<size_t>(i)], values[static_cast<size_t>(i + half)], c, s, oa, ob);
            values[static_cast<size_t>(i)] = oa;
            values[static_cast<size_t>(i + half)] = ob;
        }
        if (first) {
            for (int64_t d = 0; d < D; ++d) {
                b.dead[d] = values[static_cast<size_t>(d)];
                b.pooled[d] = values[static_cast<size_t>(d)];
            }
        } else {
            float* dst = b.pooled + block * ps;
            float* spare = b.pooled + (block + 1) * ps;
            for (int64_t d = 0; d < D; ++d) {
                dst[d] = values[static_cast<size_t>(d)];
                spare[d] = b.dead[d];
            }
            b.block_pos[0] = static_cast<int32_t>(rot_pos);
        }
    }
    return {};
}

// ---- block scores + top-k -------------------------------------------------------------------------------------

Result qsa_select(const QsaSelectPlan& plan, const QsaSelectArgs& a) {
    std::string why;
    if (!validate_select_shape(plan.shape, why)) return fail("qwen4exp host qsa_select: " + why);
    if (a.rows < 0) return fail("qwen4exp host qsa_select: negative rows");
    if (a.max_blocks <= 0) return fail("qwen4exp host qsa_select: max_blocks must be positive");
    if (a.cap <= 0) return fail("qwen4exp host qsa_select: cap must be positive");
    if (a.pooled_stride < plan.shape.idx_dim)
        return fail("qwen4exp host qsa_select: pooled_stride must be >= idx_dim");
    if (a.rows == 0) return {};
    if (a.q_idx == nullptr || a.pooled == nullptr || a.dead == nullptr || a.steps == nullptr || a.ids == nullptr)
        return fail("qwen4exp host qsa_select: null q_idx/pooled/dead/steps/ids");
    float* scores = const_cast<float*>(a.scores);
    if (scores == nullptr) {
        const uint64_t need = qsa_select_scratch_bytes(a.rows, a.max_blocks);
        if (a.scratch.data == nullptr || a.scratch.bytes < need)
            return fail("qwen4exp host qsa_select: scores is null and scratch too small/absent (needs " +
                        std::to_string(need) + " bytes)");
        scores = static_cast<float*>(a.scratch.data);
    }

    const int64_t D = plan.shape.idx_dim;
    const int64_t H = plan.shape.idx_n_head;
    const int64_t R = plan.shape.idx_block;
    const int64_t ps = a.pooled_stride;

    for (int64_t row = 0; row < a.rows; ++row) {
        const int32_t* st = a.steps + row * kQsaStepCount;
        const int64_t n_kv = st[kQsaStepNKv];
        const int64_t n_bid = st[kQsaStepNBid];
        const int64_t width = st[kQsaStepWidth];
        if (n_kv <= 0) {
            if (n_kv < 0 || width != 0)
                return fail("qwen4exp host qsa_select: malformed quiet row (n_kv=" + std::to_string(n_kv) +
                            ", width=" + std::to_string(width) + ")");
            continue;
        }
        // The selector reads n_kv, n_bid and width (not pos), exactly like upstream qsa_block_scores/topk.
        if (n_bid != n_kv / R || width != qsa_selection_width(n_kv, plan.shape))
            return fail("qwen4exp host qsa_select: step n_bid/width disagree with n_kv and geometry");
        if (width <= 0 || width > a.cap)
            return fail("qwen4exp host qsa_select: width must be > 0 and <= cap");
        if (n_bid < 0 || n_bid >= a.max_blocks)
            return fail("qwen4exp host qsa_select: n_bid exceeds max_blocks");

        const float* qrow = a.q_idx + row * H * D;
        float* scrow = scores + row * a.max_blocks;
        for (int64_t blk = 0; blk <= n_bid; ++blk) {
            const float* key = (blk == n_bid) ? a.dead : a.pooled + blk * ps;
            float total = 0.0f;
            for (int64_t h = 0; h < H; ++h) {
                const float* qh = qrow + h * D;
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot = std::fmaf(key[d], qh[d], dot);
                if (dot > 0.0f) total += dot;
            }
            if (blk == n_bid && (n_kv % R) != 0) total += 1e9f;
            scrow[blk] = total;
        }

        int32_t* out = a.ids + row * a.cap;
        if (n_kv <= width) {
            for (int64_t j = 0; j < n_kv; ++j) out[j] = static_cast<int32_t>(j);
            continue;
        }
        std::vector<std::pair<uint32_t, int32_t>> cells;
        cells.reserve(static_cast<size_t>(n_kv));
        for (int64_t blk = 0; blk <= n_bid; ++blk) {
            const int64_t w = blk < n_bid ? R : (n_kv - n_bid * R);
            const uint32_t key = order_key(scrow[blk]);
            for (int64_t c = 0; c < w; ++c)
                cells.emplace_back(key, static_cast<int32_t>(blk * R + c));
        }
        // Descending score order key, ascending cell index on ties.
        std::sort(cells.begin(), cells.end(), [](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first > y.first;
            return x.second < y.second;
        });
        std::vector<int32_t> picked;
        picked.reserve(static_cast<size_t>(width));
        for (int64_t j = 0; j < width; ++j) picked.push_back(cells[static_cast<size_t>(j)].second);
        std::sort(picked.begin(), picked.end());
        for (int64_t j = 0; j < width; ++j) out[j] = picked[static_cast<size_t>(j)];
    }
    return {};
}

// ---- attention ------------------------------------------------------------------------------------------------

namespace {

using KvMode = QsaKvMode;

struct AttnView {
    const QsaAttnPlan* plan = nullptr;
    const QsaAttnArgs* args = nullptr;
    int64_t head_dim = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t group = 0;
    int64_t page_size = 0;
    int64_t cap = 0;

    int64_t physical_row(int64_t page, int64_t kv, int64_t cell) const {
        return (page * n_head_kv + kv) * page_size + (cell % page_size);
    }

    float k_float(int64_t row, int64_t d) const {
        const QsaKvPools& p = args->pools;
        if (plan->kv_mode == KvMode::F16) {
            return fp16_bits_to_f32(p.k_pool[row * head_dim + d]);
        }
        const int64_t groups = head_dim / 64;
        const float sc = fp16_bits_to_f32(p.k_scale[row * groups + d / 64]);
        return static_cast<float>(p.k_q[row * head_dim + d]) * (finite_f32(sc) ? sc : 0.0f);
    }

    float v_float(int64_t row, int64_t d) const {
        const QsaKvPools& p = args->pools;
        if (plan->kv_mode == KvMode::F16) {
            return fp16_bits_to_f32(p.v_pool[row * head_dim + d]);
        }
        const int64_t groups = head_dim / 64;
        const float sc = fp16_bits_to_f32(p.v_scale[row * groups + d / 64]);
        return static_cast<float>(p.v_q[row * head_dim + d]) * (finite_f32(sc) ? sc : 0.0f);
    }

    void append_row(int64_t r, int64_t width) const {
        const QsaAttnArgs& a = *args;
        if (width <= 0) return;
        const int32_t* st = a.steps + r * kQsaStepCount;
        const int64_t pos = st[kQsaStepPos];
        if (pos < 0) return;
        const int64_t logical_page = pos / page_size;
        const int64_t page = a.pools.page_table[logical_page];
        if (page < 0) return;
        if (plan->kv_mode == KvMode::F16) {
            for (int64_t h = 0; h < n_head_kv; ++h) {
                const int64_t row = physical_row(page, h, pos);
                for (int64_t d = 0; d < head_dim; ++d) {
                    const int64_t src = (r * n_head_kv + h) * head_dim + d;
                    args->pools.k_pool[row * head_dim + d] = f32_to_fp16(clamp_half_finite(a.new_k[src]));
                    args->pools.v_pool[row * head_dim + d] = f32_to_fp16(clamp_half_finite(a.new_v[src]));
                }
            }
        } else {
            QsaKvPools& p = const_cast<QsaKvPools&>(a.pools);
            const int64_t groups = head_dim / 64;
            for (int64_t h = 0; h < n_head_kv; ++h) {
                const int64_t row = physical_row(page, h, pos);
                for (int64_t g = 0; g < groups; ++g) {
                    const int64_t src_base = (r * n_head_kv + h) * head_dim + g * 64;
                    float xk[64], xv[64];
                    float amax_k = 0.0f, amax_v = 0.0f;
                    for (int j = 0; j < 64; ++j) {
                        xk[j] = clamp_half_finite(a.new_k[src_base + j]);
                        xv[j] = clamp_half_finite(a.new_v[src_base + j]);
                        amax_k = max_magnitude(amax_k, abs_f32(xk[j]));
                        amax_v = max_magnitude(amax_v, abs_f32(xv[j]));
                    }
                    const auto qk = q8_group_quant(amax_k);
                    const auto qv = q8_group_quant(amax_v);
                    for (int j = 0; j < 64; ++j) {
                        p.k_q[row * head_dim + g * 64 + j] = q8_group_code(xk[j], qk);
                        p.v_q[row * head_dim + g * 64 + j] = q8_group_code(xv[j], qv);
                    }
                    p.k_scale[row * groups + g] = qk.sbits;
                    p.v_scale[row * groups + g] = qv.sbits;
                }
            }
        }
    }

    void attend(const std::string& who) const {
        const QsaAttnArgs& a = *args;
        std::vector<double> scores;
        std::vector<int64_t> rows;
        for (int64_t r = 0; r < a.rows; ++r) {
            const int64_t width = a.steps[r * kQsaStepCount + kQsaStepWidth];
            const int64_t attn_base = r * n_head * head_dim;
            if (width <= 0) {
                for (int64_t i = 0; i < n_head * head_dim; ++i) a.attn[attn_base + i] = 0.0f;
                if (a.attn_gated != nullptr)
                    for (int64_t i = 0; i < n_head * head_dim; ++i) a.attn_gated[attn_base + i] = 0.0f;
                continue;
            }
            const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t kv = h / group;
                const float* q = a.q + (r * n_head + h) * head_dim;
                scores.clear();
                rows.clear();
                for (int64_t j = 0; j < width; ++j) {
                    const int64_t cell = a.ids[r * cap + j];
                    const int64_t page = a.pools.page_table[cell / page_size];
                    if (page < 0) continue;
                    const int64_t row = physical_row(page, kv, cell);
                    double dot = 0.0;
                    for (int64_t d = 0; d < head_dim; ++d) dot += static_cast<double>(q[d]) * k_float(row, d);
                    scores.push_back(dot * scale);
                    rows.push_back(row);
                }
                const int64_t out_base = (r * n_head + h) * head_dim;
                if (scores.empty()) {
                    for (int64_t d = 0; d < head_dim; ++d) {
                        a.attn[out_base + d] = 0.0f;
                        if (a.attn_gated != nullptr) a.attn_gated[out_base + d] = 0.0f;
                    }
                    continue;
                }
                double m = scores[0];
                for (double s : scores) m = std::max(m, s);
                double sum = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - m);
                    sum += s;
                }
                const double inv = 1.0 / sum;
                for (int64_t d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t j = 0; j < rows.size(); ++j)
                        acc += (scores[j] * inv) * v_float(rows[j], d);
                    const float raw = static_cast<float>(acc);
                    a.attn[out_base + d] = raw;
                    if (a.attn_gated != nullptr) {
                        const int64_t gate_idx = ((r * n_head + h) * 2 * head_dim) + head_dim + d;
                        const double g = a.q_full[gate_idx];
                        const double sig = 1.0 / (1.0 + std::exp(-g));
                        a.attn_gated[out_base + d] = static_cast<float>(raw * sig);
                    }
                }
            }
        }
        (void) who;
    }
};

Result qsa_attention_impl(const std::string& who, const QsaAttnPlan& plan, const QsaAttnArgs& a, bool prompt) {
    if (a.rows < 0) return fail(who + ": negative rows");
    std::string why;
    if (plan.kv_mode != QsaKvMode::F16 && plan.kv_mode != QsaKvMode::INT8)
        return refused(who + ": unsupported QSA KV mode (v1 supports F16 and INT8 only)");
    if (a.pools.mode != plan.kv_mode)
        return refused(who + ": pools.mode disagrees with plan.kv_mode");
    if (!validate_attn_geometry(plan.shape, plan.kv_mode, why)) return fail(who + ": " + why);
    if (!valid_eps_nonneg(plan.eps)) return fail(who + ": eps must be finite and >= 0");
    if (!plan.gated_output && (a.q_full != nullptr || a.attn_gated != nullptr))
        return refused(who + ": gated_output is false but q_full/attn_gated were supplied");
    if (a.attn_gated != nullptr && a.q_full == nullptr)
        return fail(who + ": attn_gated requested but q_full gate is null");
    if (a.rows == 0) return {};
    const bool appends = prompt && a.attn == nullptr && a.attn_gated == nullptr;   // the rows' K/V alone
    if (!appends && a.cap <= 0) return fail(who + ": cap must be positive");
    if (a.new_k == nullptr || a.new_v == nullptr || a.steps == nullptr || a.pools.page_table == nullptr ||
        (!appends && (a.q == nullptr || a.ids == nullptr || a.attn == nullptr)))
        return fail(who + ": null q/new_k/new_v/ids/steps/attn/page_table");
    if (plan.kv_mode == QsaKvMode::F16) {
        if (a.pools.k_pool == nullptr || a.pools.v_pool == nullptr)
            return fail(who + ": F16 pools need k_pool and v_pool");
    } else {
        if (a.pools.k_q == nullptr || a.pools.v_q == nullptr || a.pools.k_scale == nullptr ||
            a.pools.v_scale == nullptr)
            return fail(who + ": INT8 pools need k_q, v_q, k_scale and v_scale");
    }

    AttnView view;
    view.plan = &plan;
    view.args = &a;
    view.head_dim = plan.shape.head_dim;
    view.n_head = plan.shape.n_head;
    view.n_head_kv = plan.shape.n_head_kv;
    view.group = plan.shape.n_head / plan.shape.n_head_kv;
    view.page_size = plan.shape.page_size;
    view.cap = a.cap;

    // Validate steps/ids host-side, then append all active rows before any attention reads the pools.
    std::vector<int64_t> widths(static_cast<size_t>(a.rows), 0);
    for (int64_t r = 0; r < a.rows; ++r) {
        const int32_t* st = a.steps + r * kQsaStepCount;
        const int64_t width = st[kQsaStepWidth];
        if (width < 0 || (!appends && width > a.cap))
            return fail(who + ": row width out of range [0, cap]");
        widths[static_cast<size_t>(r)] = width;
        if (width > 0) {
            if (st[kQsaStepPos] < 0) return fail(who + ": active row has negative step position");
            for (int64_t j = 0; !appends && j < width; ++j) {
                if (a.ids[r * a.cap + j] < 0)
                    return fail(who + ": negative selected cell id");
            }
        }
    }
    for (int64_t r = 0; r < a.rows; ++r) view.append_row(r, widths[static_cast<size_t>(r)]);
    if (!appends) view.attend(who);
    return {};
}

}  // namespace

Result qsa_decode_attn(const QsaAttnPlan& plan, const QsaAttnArgs& args) {
    return qsa_attention_impl("qwen4exp host qsa_decode_attn", plan, args, false);
}

Result qsa_prompt_attn(const QsaAttnPlan& plan, const QsaAttnArgs& args) {
    return qsa_attention_impl("qwen4exp host qsa_prompt_attn", plan, args, true);
}

}  // namespace basalt::models::qwen4exp::backend_ext::host
