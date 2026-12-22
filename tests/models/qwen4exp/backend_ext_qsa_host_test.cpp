// tests/models/qwen4exp/backend_ext_qsa_host_test.cpp - host-only parity/refusal tests for the Phase 2 QSA
// extension ops (indexer append/pooling, block-score top-k selection, paged F16/INT8 attention with append,
// prompt/decode equivalence, GQA, non-contiguous pages, gating and malformed args).  No CUDA calls.
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/backend_ext_host.hpp"

#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp::backend_ext;
using namespace basalt::models::qwen4exp::backend_ext::host;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

bool near(float a, float b, float tol = 1e-5f) {
    const float d = std::fabs(a - b);
    const float s = std::max(std::fabs(a), std::fabs(b));
    return d <= tol * (1.0f + s);
}

bool near_vec(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-5f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!near(a[i], b[i], tol)) return false;
    return true;
}

uint16_t f16_bits(float f) { return basalt::kernels::f16_from_f32(f); }
float f16_val(uint16_t h) { return basalt::kernels::f32_from_f16(h); }

float clamp_half(float v) { return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v; }

/// Independent INT8 KV group quantizer (same public convention as kv_q8.hpp / q8_1_finite.hpp): 64 values.
uint16_t quantize_group(const float* src, int8_t* codes) {
    float x[64];
    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) {
        x[j] = clamp_half(src[j]);
        amax = std::max(amax, std::fabs(x[j]));
    }
    const uint16_t sbits = amax > 0.0f ? f16_bits(std::min(amax / 127.0f, 65504.0f)) : 0;
    const float sf = f16_val(sbits);
    const int qcap = sf > 0.0f ? static_cast<int>(std::min(127.0f, std::floor(65504.0f / sf))) : 0;
    for (int j = 0; j < 64; ++j) {
        int q = 0;
        if (sf > 0.0f) {
            q = static_cast<int>(std::nearbyint(x[j] / sf));
            q = std::max(-qcap, std::min(qcap, q));
        }
        codes[j] = static_cast<int8_t>(q);
    }
    return sbits;
}

// ---- indexer append reference ---------------------------------------------------------------------------------

struct RefIndexState {
    int D = 0, R = 0, n_rot = 0, ps = 0, max_cells = 0, pos_base = 0;
    std::vector<float> tail, dead, pooled;
    int32_t block_pos = 0x12345678;
};

RefIndexState ref_index_run(const RefIndexState& init, const std::vector<float>& raw, int rows,
                            const std::vector<int32_t>* pos_dev, const std::vector<float>& gamma, float eps,
                            const std::vector<float>& cos_tab, const std::vector<float>& sin_tab) {
    RefIndexState st = init;
    const int D = st.D, R = st.R, half = st.n_rot / 2, ps = st.ps;
    const int64_t pooled_rows = st.max_cells / R + 2;
    if (st.pooled.size() != static_cast<size_t>(pooled_rows * ps)) st.pooled.assign(pooled_rows * ps, 0.0f);
    for (int row = 0; row < rows; ++row) {
        const int64_t cell = pos_dev != nullptr ? (*pos_dev)[static_cast<size_t>(row)] : row;
        if (cell < 0 || cell >= st.max_cells) continue;
        const int64_t slot = cell % R;
        auto incoming = [&](int d) { return f16_val(f16_bits(raw[static_cast<size_t>(row * D + d)])); };
        if (slot < R - 1) {
            for (int d = 0; d < D; ++d) st.tail[static_cast<size_t>(slot * D + d)] = incoming(d);
        }
        const bool first = (cell == 0), complete = (slot == R - 1);
        if (!first && !complete) continue;
        std::vector<double> mean(D, 0.0);
        for (int d = 0; d < D; ++d) {
            double sum = 0.0;
            if (first) {
                const double x = incoming(d);
                for (int j = 0; j < R; ++j) sum += x;
            } else {
                for (int j = 0; j < R - 1; ++j) sum += st.tail[static_cast<size_t>(j * D + d)];
                sum += incoming(d);
            }
            mean[static_cast<size_t>(d)] = sum / R;
        }
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += mean[static_cast<size_t>(d)] * mean[static_cast<size_t>(d)];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        std::vector<float> values(D);
        for (int d = 0; d < D; ++d)
            values[static_cast<size_t>(d)] =
                static_cast<float>(inv * mean[static_cast<size_t>(d)] * gamma[static_cast<size_t>(d)]);
        const int block = complete ? static_cast<int>(cell / R) : 0;
        const int rot_pos = complete ? st.pos_base + block * R : 0;
        for (int i = 0; i < half; ++i) {
            const float c = cos_tab[static_cast<size_t>(rot_pos * half + i)];
            const float s = sin_tab[static_cast<size_t>(rot_pos * half + i)];
            const float a = values[static_cast<size_t>(i)], b = values[static_cast<size_t>(i + half)];
            values[static_cast<size_t>(i)] = a * c - b * s;
            values[static_cast<size_t>(i + half)] = a * s + b * c;
        }
        if (first) {
            for (int d = 0; d < D; ++d) {
                st.dead[static_cast<size_t>(d)] = values[static_cast<size_t>(d)];
                st.pooled[static_cast<size_t>(d)] = values[static_cast<size_t>(d)];
            }
        } else {
            for (int d = 0; d < D; ++d) {
                st.pooled[static_cast<size_t>(block * ps + d)] = values[static_cast<size_t>(d)];
                st.pooled[static_cast<size_t>((block + 1) * ps + d)] = st.dead[static_cast<size_t>(d)];
            }
            st.block_pos = rot_pos;
        }
    }
    return st;
}

void test_index_append() {
    const int D = 8, R = 4, n_rot = 4, max_cells = 12, ps = 10, pos_base = 8;
    const int max_pos = pos_base + max_cells;
    const int half = n_rot / 2;
    std::vector<float> cos_tab(static_cast<size_t>(max_pos * half));
    std::vector<float> sin_tab(cos_tab.size());
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            if (p == 0) {
                cos_tab[static_cast<size_t>(i)] = 1.25f;  // emulates a scaled row 0 (mscale)
                sin_tab[static_cast<size_t>(i)] = 0.0f;
            } else {
                const float ang = 0.17f * p + 0.31f * i;
                cos_tab[static_cast<size_t>(p * half + i)] = std::cos(ang);
                sin_tab[static_cast<size_t>(p * half + i)] = std::sin(ang);
            }
        }
    }
    std::vector<float> gamma(D);
    for (int d = 0; d < D; ++d) gamma[static_cast<size_t>(d)] = 0.75f + 0.125f * (d % 5);
    const int T = 10;
    std::vector<float> raw(static_cast<size_t>(T * D));
    for (int i = 0; i < T * D; ++i)
        raw[static_cast<size_t>(i)] = 0.37f * static_cast<float>((i * 11 + 3) % 23 - 11) + 0.0007f * i;

    const int pooled_rows = max_cells / R + 2;
    RefIndexState init;
    init.D = D;
    init.R = R;
    init.n_rot = n_rot;
    init.ps = ps;
    init.max_cells = max_cells;
    init.pos_base = pos_base;
    init.tail.assign(static_cast<size_t>((R - 1) * D), 0.0f);
    init.dead.assign(D, 0.0f);
    init.pooled.assign(static_cast<size_t>(pooled_rows * ps), 123.0f);  // padding sentinel
    init.block_pos = 0x12345678;

    auto make_args = [&](QsaIndexPlan& plan, QsaIndexArgs& args, std::vector<float>& tail, std::vector<float>& dead,
                         std::vector<float>& pooled, std::vector<int32_t>& block_pos, const std::vector<float>& rawk,
                         const std::vector<int32_t>* pos, int rows, int pos_base_in) {
        plan = QsaIndexPlan{};
        plan.shape.idx_dim = D;
        plan.shape.idx_block = R;
        plan.shape.n_rot = n_rot;
        plan.eps = 1e-6f;
        plan.idx_k_norm = gamma.data();
        args = QsaIndexArgs{};
        args.raw_k = rawk.data();
        args.pos_dev = pos != nullptr ? pos->data() : nullptr;
        args.pos_base = pos_base_in;
        args.cos_tab = cos_tab.data();
        args.sin_tab = sin_tab.data();
        args.buffers.tail = tail.data();
        args.buffers.dead = dead.data();
        args.buffers.pooled = pooled.data();
        args.buffers.pooled_stride = ps;
        args.buffers.block_pos = block_pos.data();
        args.buffers.max_cells = max_cells;
        args.rows = rows;
    };

    // One batch with implicit positions 0..T-1 vs independent sequential reference.
    {
        std::vector<float> tail = init.tail, dead = init.dead, pooled = init.pooled;
        std::vector<int32_t> bp(1, init.block_pos);
        QsaIndexPlan plan;
        QsaIndexArgs args;
        make_args(plan, args, tail, dead, pooled, bp, raw, nullptr, T, pos_base);
        check(qsa_index_append(plan, args).ok(), "qsa_index_append batch succeeds");
        RefIndexState ref = ref_index_run(init, raw, T, nullptr, gamma, plan.eps, cos_tab, sin_tab);
        check(near_vec(dead, ref.dead, 2e-5f), "index append dead matches reference (scaled row 0)");
        bool pooled_ok = true;
        for (int r = 0; r < pooled_rows; ++r)
            for (int d = 0; d < D; ++d)
                pooled_ok = pooled_ok &&
                            near(pooled[static_cast<size_t>(r * ps + d)], ref.pooled[static_cast<size_t>(r * ps + d)],
                                 2e-5f);
        check(pooled_ok, "index append pooled blocks/spare/padded stride match reference");
        check(tail == ref.tail, "index append tail holds f16-rounded raw keys");
        check(bp[0] == ref.block_pos && bp[0] == pos_base + R,
              "index append block_pos is last completed block start");
        // Padding columns in pooled rows were never written.
        bool pad_ok = true;
        for (int r = 0; r < pooled_rows; ++r)
            for (int d = D; d < ps; ++d)
                pad_ok = pad_ok && pooled[static_cast<size_t>(r * ps + d)] == 123.0f;
        check(pad_ok, "index append leaves pooled padding untouched");
    }

    // Split calls (implicit positions for cells 0..3, then explicit positions 4..9) equal the single batch.
    {
        std::vector<float> tail = init.tail, dead = init.dead, pooled = init.pooled;
        std::vector<int32_t> bp(1, init.block_pos);
        QsaIndexPlan plan;
        QsaIndexArgs args;
        make_args(plan, args, tail, dead, pooled, bp, raw, nullptr, 4, pos_base);
        check(qsa_index_append(plan, args).ok(), "index append first chunk succeeds");
        // after partial chunk: tail has cells 0..2 at slots 0..2, cell 3 completed block 0
        check(tail[0 * D + 0] == f16_val(f16_bits(raw[0 * D + 0])), "index append stores rounded tail slot 0");
        check(tail[2 * D + 1] == f16_val(f16_bits(raw[2 * D + 1])), "index append stores rounded tail slot 2");
        check(bp[0] == pos_base, "index append block 0 completion sets block_pos to pos_base");
        std::vector<int32_t> pos_rest;
        for (int i = 4; i < T; ++i) pos_rest.push_back(i);
        std::vector<float> raw_rest(raw.begin() + 4 * D, raw.end());
        args.raw_k = raw_rest.data();
        args.pos_dev = pos_rest.data();
        args.rows = T - 4;
        check(qsa_index_append(plan, args).ok(), "index append second chunk succeeds");

        RefIndexState ref = ref_index_run(init, raw, T, nullptr, gamma, plan.eps, cos_tab, sin_tab);
        check(near_vec(dead, ref.dead, 2e-5f) && tail == ref.tail, "split append matches single batch (tail/dead)");
        bool ok = true;
        for (int r = 0; r < pooled_rows; ++r)
            for (int d = 0; d < D; ++d)
                ok = ok && near(pooled[static_cast<size_t>(r * ps + d)], ref.pooled[static_cast<size_t>(r * ps + d)],
                                2e-5f);
        check(ok && bp[0] == ref.block_pos, "split append matches single batch (pooled/block_pos)");
    }

    // Out-of-range positions are skipped defensively; partial tail round-trip only.
    {
        std::vector<float> tail(init.tail.size(), 0.0f), dead(init.dead.size(), 0.0f);
        std::vector<float> pooled(init.pooled.size(), 0.0f);
        std::vector<int32_t> bp(1, 0x11111111);
        std::vector<int32_t> positions = {0, 1, max_cells, -1};
        std::vector<float> raw2(4 * D, 0.0f);
        for (int i = 0; i < 4 * D; ++i) raw2[static_cast<size_t>(i)] = raw[static_cast<size_t>(i)];
        QsaIndexPlan plan;
        QsaIndexArgs args;
        make_args(plan, args, tail, dead, pooled, bp, raw2, &positions, 4, 0);
        check(qsa_index_append(plan, args).ok(), "index append skips out-of-range device positions");
        check(bp[0] == 0x11111111, "index append partial block leaves block_pos untouched");
        // rows with cells 0 and 1 were appended: tail slot 0 = raw row 0, tail slot 1 = raw row 1.
        bool t_ok = true;
        for (int d = 0; d < D; ++d) {
            t_ok = t_ok && tail[static_cast<size_t>(0 * D + d)] == f16_val(f16_bits(raw2[static_cast<size_t>(0 * D + d)]));
            t_ok = t_ok && tail[static_cast<size_t>(1 * D + d)] == f16_val(f16_bits(raw2[static_cast<size_t>(1 * D + d)]));
        }
        check(t_ok, "index append out-of-range skip still stored valid cells");

        // Refusals.
        auto fresh = [&](QsaIndexPlan& p, QsaIndexArgs& a, std::vector<float>& t, std::vector<float>& dd,
                         std::vector<float>& pp, std::vector<int32_t>& b) {
            make_args(p, a, t, dd, pp, b, raw, nullptr, T, pos_base);
        };
        std::vector<float> tt = init.tail, dd = init.dead, pp = init.pooled;
        std::vector<int32_t> bb(1, 0);
        QsaIndexPlan p;
        QsaIndexArgs a;
        fresh(p, a, tt, dd, pp, bb);
        p.eps = 0.0f;
        check(!qsa_index_append(p, a).ok(), "index append refuses eps=0");
        p.eps = std::numeric_limits<float>::quiet_NaN();
        check(!qsa_index_append(p, a).ok(), "index append refuses NaN eps");
        p.eps = 1e-6f;
        p.shape.n_rot = 3;
        check(!qsa_index_append(p, a).ok(), "index append refuses odd n_rot");
        p.shape.n_rot = 12;
        check(!qsa_index_append(p, a).ok(), "index append refuses n_rot > idx_dim");
        fresh(p, a, tt, dd, pp, bb);
        p.shape.idx_block = 1;
        check(!qsa_index_append(p, a).ok(), "index append refuses idx_block < 2");
        fresh(p, a, tt, dd, pp, bb);
        a.buffers.max_cells = 0;
        check(!qsa_index_append(p, a).ok(), "index append refuses max_cells=0");
        fresh(p, a, tt, dd, pp, bb);
        a.buffers.pooled_stride = D - 1;
        check(!qsa_index_append(p, a).ok(), "index append refuses pooled_stride < idx_dim");
        fresh(p, a, tt, dd, pp, bb);
        a.pos_base = -1;
        check(!qsa_index_append(p, a).ok(), "index append refuses negative pos_base");
        fresh(p, a, tt, dd, pp, bb);
        a.raw_k = nullptr;
        check(!qsa_index_append(p, a).ok(), "index append refuses null raw_k");
        fresh(p, a, tt, dd, pp, bb);
        a.buffers.tail = nullptr;
        check(!qsa_index_append(p, a).ok(), "index append refuses null tail");
        fresh(p, a, tt, dd, pp, bb);
        a.rows = -1;
        check(!qsa_index_append(p, a).ok(), "index append refuses negative rows");
        fresh(p, a, tt, dd, pp, bb);
        a.rows = 0;
        a.raw_k = nullptr;
        check(qsa_index_append(p, a).ok(), "index append accepts rows=0");
    }
}

// ---- select test ----------------------------------------------------------------------------------------------

void fill_pool_row(std::vector<float>& pooled, int ps, int row, const std::vector<float>& vals) {
    for (size_t d = 0; d < vals.size(); ++d)
        pooled[static_cast<size_t>(row * ps) + d] = vals[d];
}

void test_select() {
    const int D = 4, H = 2, R = 4, top_k = 2, ps = 6;  // wmax = top_k + R - 1 = 5
    const int max_blocks = 8, cap = 5, rows = 5;
    QsaShape shape;
    shape.idx_dim = D;
    shape.idx_n_head = H;
    shape.idx_block = R;
    shape.idx_top_k = top_k;
    // pooled rows: block 0 and 1 have equal score 5, block 2 score 2; key dim0 negative to test per-head ReLU.
    std::vector<float> pooled(static_cast<size_t>((max_blocks + 1) * ps), 0.0f);
    fill_pool_row(pooled, ps, 0, {3.0f, 2.0f, 0.0f, 0.0f});
    fill_pool_row(pooled, ps, 1, {3.0f, 2.0f, 0.0f, 0.0f});
    fill_pool_row(pooled, ps, 2, {-5.0f, 7.0f, 0.0f, 0.0f});  // ReLU(-5)+7 = 7 (naive ReLU(-5+7)=2)
    fill_pool_row(pooled, ps, 3, {0.0f, 0.0f, 0.0f, 0.0f});
    const std::vector<float> dead = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> q_idx(static_cast<size_t>(rows * H * D), 0.0f);
    for (int r = 0; r < rows; ++r) {
        // head 0 reads dim 0, head 1 reads dim 1 -> score = ReLU(key[0]) + ReLU(key[1])
        q_idx[static_cast<size_t>((r * H + 0) * D + 0)] = 1.0f;
        q_idx[static_cast<size_t>((r * H + 1) * D + 1)] = 1.0f;
    }
    // Steps rows:
    // 0: n_kv=10 (n_bid=2,width=5): tail b2 weight 2 + 1e9 -> cells 8,9 + top 3 of tied blocks 0/1 -> 0,1,2
    // 1: n_kv=9  (n_bid=2,width=5): tail b2 weight 1 + 1e9 -> cell 8 + top 4 of tied blocks 0/1 -> 0,1,2,3
    // 2: n_kv=7  (n_bid=1,width=5): tail b1 weight 3 + 1e9 -> cells 4,5,6 + top 2 of block0 -> 0,1
    // 3: n_kv=4  (n_bid=1,width=4): identity 0..3
    // 4: quiet (n_kv=0,pos=0,n_bid=-1,width=0)
    std::vector<int32_t> steps(static_cast<size_t>(rows * kQsaStepCount), 0);
    auto set_step = [&](int r, int pos, int n_kv, int n_bid, int width) {
        int32_t* st = steps.data() + r * kQsaStepCount;
        st[kQsaStepPos] = pos;
        st[kQsaStepNKv] = n_kv;
        st[kQsaStepNBid] = n_bid;
        st[kQsaStepWidth] = width;
    };
    set_step(0, 9, 10, 2, 5);
    set_step(1, 8, 9, 2, 5);
    set_step(2, 6, 7, 1, 5);
    set_step(3, 3, 4, 1, 4);
    set_step(4, 0, 0, -1, 0);

    std::vector<int32_t> ids(static_cast<size_t>(rows * cap), -777);
    std::vector<float> scores(static_cast<size_t>(rows * max_blocks), -999.0f);
    QsaSelectPlan plan;
    plan.shape = shape;
    QsaSelectArgs args;
    args.q_idx = q_idx.data();
    args.pooled = pooled.data();
    args.pooled_stride = ps;
    args.dead = dead.data();
    args.steps = steps.data();
    args.scores = scores.data();
    args.ids = ids.data();
    args.cap = cap;
    args.max_blocks = max_blocks;
    args.rows = rows;
    check(qsa_select(plan, args).ok(), "qsa_select with explicit scores succeeds");

    auto row_ids = [&](int r) {
        return std::vector<int32_t>(ids.begin() + static_cast<long>(r * cap),
                                    ids.begin() + static_cast<long>(r * cap + cap));
    };
    check(row_ids(0) == std::vector<int32_t>{0, 1, 2, 8, 9}, "qsa_select tail bias + tie rule (n_kv=10)");
    check(row_ids(1) == std::vector<int32_t>{0, 1, 2, 3, 8}, "qsa_select tail bias + tie rule (n_kv=9)");
    check(row_ids(2) == std::vector<int32_t>{0, 1, 4, 5, 6}, "qsa_select tail weight 3 + tie rule (n_kv=7)");
    {
        const std::vector<int32_t> r3 = row_ids(3);
        check(r3.size() == static_cast<size_t>(cap) && r3[0] == 0 && r3[1] == 1 && r3[2] == 2 && r3[3] == 3 &&
                  r3[4] == -777,
              "qsa_select identity when n_kv <= width (writes width cells only)");
    }
    bool quiet_untouched = true;
    for (int j = 0; j < cap; ++j) quiet_untouched = quiet_untouched && ids[4 * cap + j] == -777;
    check(quiet_untouched, "qsa_select quiet row writes no ids");
    // Scores: row0 block scores = 5, 5, 1e9+1; row3 block1 scored from dead with no tail bias = 1.
    check(near(scores[0 * max_blocks + 0], 5.0f) && near(scores[0 * max_blocks + 1], 5.0f) &&
              scores[0 * max_blocks + 2] == 1e9f + 1.0f,
          "qsa_select scores row0 match block scores and tail bias");
    check(near(scores[2 * max_blocks + 1], 1e9f + 1.0f), "qsa_select tail block uses dead key");
    // block2 score should never be read from pooled[2]; make pooled[2] suspicious and re-check with dead=2.
    check(near(scores[3 * max_blocks + 1], 1.0f), "qsa_select complete tail block has no +1e9 bias");

    // Scratch path (scores null) equals explicit scores path.
    {
        std::vector<int32_t> ids2(static_cast<size_t>(rows * cap), -777);
        const uint64_t need = qsa_select_scratch_bytes(rows, max_blocks);
        std::vector<uint8_t> scratch(static_cast<size_t>(need), 0);
        QsaSelectArgs a2 = args;
        a2.scores = nullptr;
        a2.ids = ids2.data();
        a2.scratch.data = scratch.data();
        a2.scratch.bytes = scratch.size();
        check(qsa_select(plan, a2).ok(), "qsa_select with internal scratch succeeds");
        check(ids2 == ids, "qsa_select scratch path matches external scores path");
        a2.scratch.bytes = need - 1;
        check(!qsa_select(plan, a2).ok(), "qsa_select refuses undersized scratch");
        a2.scratch.data = nullptr;
        check(!qsa_select(plan, a2).ok(), "qsa_select refuses absent scratch when scores null");
    }

    // Per-head ReLU check on a row whose complete block 2 is the pooled key {-5, 7}: block2 scores 7, not 2.
    {
        QsaSelectArgs a3 = args;
        a3.rows = 1;
        std::vector<int32_t> ids1(cap, -1);
        std::vector<float> sc1(max_blocks, 0.0f);
        std::vector<int32_t> st2 = {12, 13, 3, 5};  // n_kv=13: blocks 0..2 complete, tail block 3
        std::vector<int32_t> bigger_steps(rows * kQsaStepCount, 0);
        std::copy(steps.begin(), steps.end(), bigger_steps.begin());
        std::copy(st2.begin(), st2.end(), bigger_steps.begin());
        a3.steps = bigger_steps.data();
        a3.ids = ids1.data();
        a3.scores = sc1.data();
        check(qsa_select(plan, a3).ok(), "qsa_select per-head ReLU row succeeds");
        check(near(sc1[2], 7.0f), "qsa_select sums ReLU per indexer head (not ReLU of summed heads)");
        check(ids1 == std::vector<int32_t>({8, 9, 10, 11, 12}), "qsa_select selects tail + higher score block");
    }

    // Refusals.
    {
        QsaSelectArgs a = args;
        std::vector<int32_t> ids_bad(static_cast<size_t>(rows * cap), 0);
        a.ids = ids_bad.data();
        a.cap = 0;
        check(!qsa_select(plan, a).ok(), "qsa_select refuses cap=0");
        a = args;
        a.ids = ids_bad.data();
        a.max_blocks = 0;
        check(!qsa_select(plan, a).ok(), "qsa_select refuses max_blocks=0");
        a = args;
        a.ids = ids_bad.data();
        a.pooled_stride = D - 1;
        check(!qsa_select(plan, a).ok(), "qsa_select refuses pooled_stride < idx_dim");
        a = args;
        a.ids = ids_bad.data();
        a.q_idx = nullptr;
        check(!qsa_select(plan, a).ok(), "qsa_select refuses null q_idx");
        a = args;
        a.ids = ids_bad.data();
        a.rows = -1;
        check(!qsa_select(plan, a).ok(), "qsa_select refuses negative rows");
        QsaSelectPlan pb = plan;
        pb.shape.idx_block = 1;
        check(!qsa_select(pb, args).ok(), "qsa_select refuses idx_block < 2");
        pb = plan;
        pb.shape.idx_top_k = 0;
        check(!qsa_select(pb, args).ok(), "qsa_select refuses idx_top_k=0");

        // Inconsistent step values (host-reference validation).
        std::vector<int32_t> bad_steps = steps;
        bad_steps[kQsaStepWidth] = 4;  // n_kv=10 -> expected 5
        a = args;
        a.ids = ids_bad.data();
        a.steps = bad_steps.data();
        check(!qsa_select(plan, a).ok(), "qsa_select refuses width mismatching n_kv");
        bad_steps = steps;
        bad_steps[kQsaStepNBid] = 1;  // n_kv=10 -> expected 2
        a.steps = bad_steps.data();
        check(!qsa_select(plan, a).ok(), "qsa_select refuses n_bid mismatching n_kv");
        bad_steps = steps;
        bad_steps[kQsaStepWidth] = cap + 1;
        a.steps = bad_steps.data();
        check(!qsa_select(plan, a).ok(), "qsa_select refuses width > cap");
    }
}

// ---- attention test -------------------------------------------------------------------------------------------

struct AttnFixture {
    QsaShape shape;
    QsaKvMode mode = QsaKvMode::F16;
    int64_t pages = 0;
    std::vector<int32_t> page_table;
    std::vector<uint16_t> k_pool, v_pool;
    std::vector<int8_t> k_q, v_q;
    std::vector<uint16_t> k_scale, v_scale;
};

int64_t physical_row(const QsaShape& s, int64_t page, int64_t kv, int64_t cell) {
    return (page * s.n_head_kv + kv) * s.page_size + (cell % s.page_size);
}

/// Deterministic initial pool content (quantized per format) for every physical row.
AttnFixture make_fixture(const QsaShape& shape, QsaKvMode mode, int64_t pages, const std::vector<int32_t>& table) {
    AttnFixture f;
    f.shape = shape;
    f.mode = mode;
    f.pages = pages;
    f.page_table = table;
    const int64_t rows = pages * shape.n_head_kv * shape.page_size;
    const int64_t D = shape.head_dim;
    if (mode == QsaKvMode::F16) {
        f.k_pool.resize(static_cast<size_t>(rows * D));
        f.v_pool.resize(static_cast<size_t>(rows * D));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t d = 0; d < D; ++d) {
                const float kv = 0.05f * static_cast<float>(((r * 7 + d * 3) % 17) - 8);
                const float vv = 0.04f * static_cast<float>(((r * 5 + d * 11) % 19) - 9);
                f.k_pool[static_cast<size_t>(r * D + d)] = f16_bits(clamp_half(kv));
                f.v_pool[static_cast<size_t>(r * D + d)] = f16_bits(clamp_half(vv));
            }
    } else {
        const int64_t groups = D / 64;
        f.k_q.resize(static_cast<size_t>(rows * D));
        f.v_q.resize(static_cast<size_t>(rows * D));
        f.k_scale.resize(static_cast<size_t>(rows * groups));
        f.v_scale.resize(static_cast<size_t>(rows * groups));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < groups; ++g) {
                float kx[64], vx[64];
                for (int j = 0; j < 64; ++j) {
                    const int64_t d = g * 64 + j;
                    kx[j] = 0.1f * static_cast<float>(((r * 7 + d * 3) % 17) - 8);
                    vx[j] = 0.08f * static_cast<float>(((r * 5 + d * 11) % 19) - 9);
                }
                f.k_scale[static_cast<size_t>(r * groups + g)] =
                    quantize_group(kx, &f.k_q[static_cast<size_t>(r * D + g * 64)]);
                f.v_scale[static_cast<size_t>(r * groups + g)] =
                    quantize_group(vx, &f.v_q[static_cast<size_t>(r * D + g * 64)]);
            }
        }
    }
    return f;
}

struct RefPools {
    const QsaShape* shape;
    QsaKvMode mode;
    std::vector<int32_t> page_table;
    std::vector<uint16_t> k_pool, v_pool;
    std::vector<int8_t> k_q, v_q;
    std::vector<uint16_t> k_scale, v_scale;
};

void ref_append(RefPools& p, int64_t row, int64_t pos, int width, const float* new_k, const float* new_v) {
    if (width <= 0 || pos < 0) return;
    const QsaShape& s = *p.shape;
    const int64_t page = p.page_table[static_cast<size_t>(pos / s.page_size)];
    if (page < 0) return;
    const int64_t D = s.head_dim;
    if (p.mode == QsaKvMode::F16) {
        for (int64_t h = 0; h < s.n_head_kv; ++h) {
            const int64_t pr = physical_row(s, page, h, pos);
            for (int64_t d = 0; d < D; ++d) {
                const int64_t src = (row * s.n_head_kv + h) * D + d;
                p.k_pool[static_cast<size_t>(pr * D + d)] = f16_bits(clamp_half(new_k[src]));
                p.v_pool[static_cast<size_t>(pr * D + d)] = f16_bits(clamp_half(new_v[src]));
            }
        }
    } else {
        const int64_t groups = D / 64;
        for (int64_t h = 0; h < s.n_head_kv; ++h) {
            const int64_t pr = physical_row(s, page, h, pos);
            for (int64_t g = 0; g < groups; ++g) {
                const int64_t src = (row * s.n_head_kv + h) * D + g * 64;
                p.k_scale[static_cast<size_t>(pr * groups + g)] =
                    quantize_group(new_k + src, &p.k_q[static_cast<size_t>(pr * D + g * 64)]);
                p.v_scale[static_cast<size_t>(pr * groups + g)] =
                    quantize_group(new_v + src, &p.v_q[static_cast<size_t>(pr * D + g * 64)]);
            }
        }
    }
}

std::vector<float> ref_attention_row(const RefPools& p, const QsaShape& s, int64_t head, const float* qhead,
                                     const int32_t* ids, int width) {
    const int64_t D = s.head_dim;
    const int64_t group = s.n_head / s.n_head_kv;
    const int64_t kv = head / group;
    std::vector<float> out(static_cast<size_t>(D), 0.0f);
    std::vector<double> scores;
    std::vector<std::pair<int64_t, int64_t>> cells;  // physical row, cell index
    for (int j = 0; j < width; ++j) {
        const int64_t cell = ids[j];
        const int64_t page = p.page_table[static_cast<size_t>(cell / s.page_size)];
        if (page < 0) continue;
        const int64_t pr = physical_row(s, page, kv, cell);
        double dot = 0.0;
        if (p.mode == QsaKvMode::F16) {
            for (int64_t d = 0; d < D; ++d)
                dot += static_cast<double>(qhead[d]) * f16_val(p.k_pool[static_cast<size_t>(pr * D + d)]);
        } else {
            const int64_t groups = D / 64;
            for (int64_t d = 0; d < D; ++d) {
                const float sc = f16_val(p.k_scale[static_cast<size_t>(pr * groups + d / 64)]);
                const double k = static_cast<double>(p.k_q[static_cast<size_t>(pr * D + d)]) *
                                 (std::isfinite(sc) ? sc : 0.0f);
                dot += static_cast<double>(qhead[d]) * k;
            }
        }
        scores.push_back(dot / std::sqrt(static_cast<double>(D)));
        cells.emplace_back(pr, cell);
    }
    if (scores.empty()) return out;
    double m = scores[0];
    for (double v : scores) m = std::max(m, v);
    double sum = 0.0;
    for (double& v : scores) {
        v = std::exp(v - m);
        sum += v;
    }
    for (int64_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (size_t j = 0; j < cells.size(); ++j) {
            const int64_t pr = cells[j].first;
            double v;
            if (p.mode == QsaKvMode::F16) {
                v = f16_val(p.v_pool[static_cast<size_t>(pr * D + d)]);
            } else {
                const int64_t groups = D / 64;
                const float sc = f16_val(p.v_scale[static_cast<size_t>(pr * groups + d / 64)]);
                v = static_cast<double>(p.v_q[static_cast<size_t>(pr * D + d)]) *
                    (std::isfinite(sc) ? sc : 0.0f);
            }
            acc += (scores[j] / sum) * v;
        }
        out[static_cast<size_t>(d)] = static_cast<float>(acc);
    }
    return out;
}

void set_attn_args(QsaAttnArgs& a, AttnFixture& f, const std::vector<float>& q, const std::vector<float>& q_full,
                   const std::vector<float>& new_k, const std::vector<float>& new_v,
                   const std::vector<int32_t>& ids, const std::vector<int32_t>& steps, std::vector<float>& attn,
                   std::vector<float>* attn_gated, int rows, int cap) {
    a = QsaAttnArgs{};
    a.q = q.data();
    a.q_full = q_full.empty() ? nullptr : q_full.data();
    a.new_k = new_k.data();
    a.new_v = new_v.data();
    a.pools.mode = f.mode;
    a.pools.page_table = f.page_table.data();
    if (f.mode == QsaKvMode::F16) {
        a.pools.k_pool = f.k_pool.data();
        a.pools.v_pool = f.v_pool.data();
    } else {
        a.pools.k_q = f.k_q.data();
        a.pools.v_q = f.v_q.data();
        a.pools.k_scale = f.k_scale.data();
        a.pools.v_scale = f.v_scale.data();
    }
    a.ids = ids.data();
    a.steps = steps.data();
    a.cap = cap;
    a.attn = attn.data();
    a.attn_gated = attn_gated != nullptr ? attn_gated->data() : nullptr;
    a.rows = rows;
}

void test_attention_one_mode(QsaKvMode mode, const char* label) {
    QsaShape shape;
    shape.n_head = 4;
    shape.n_head_kv = 2;
    shape.head_dim = 64;
    shape.n_rot = 8;
    shape.idx_n_head = 2;
    shape.idx_dim = 8;
    shape.idx_block = 4;
    shape.idx_top_k = 8;
    shape.page_size = 4;
    const int64_t pages = 4;
    const std::vector<int32_t> table = {2, 0, 3, 1};  // non-identity page table
    const int64_t D = shape.head_dim;
    const int64_t H = shape.n_head, KV = shape.n_head_kv;
    const int cap = 8;

    // --- single-row decode with append, GQA, gating ---
    {
        AttnFixture f = make_fixture(shape, mode, pages, table);
        std::vector<float> q(static_cast<size_t>(H * D));
        for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < D; ++d)
                q[static_cast<size_t>(h * D + d)] =
                    0.1f * static_cast<float>(((h * 13 + d * 5) % 21) - 10) + 0.01f * h;
        std::vector<float> q_full(static_cast<size_t>(H * 2 * D), 0.0f);
        for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < D; ++d) {
                q_full[static_cast<size_t>(h * 2 * D + d)] = q[static_cast<size_t>(h * D + d)];
                q_full[static_cast<size_t>(h * 2 * D + D + d)] =
                    0.2f * static_cast<float>(((h * 3 + d * 7) % 19) - 9);
            }
        std::vector<float> new_k(static_cast<size_t>(KV * D)), new_v(new_k.size());
        for (size_t i = 0; i < new_k.size(); ++i) {
            new_k[i] = 0.09f * static_cast<float>((static_cast<int>(i) * 7 + 2) % 17 - 8);
            new_v[i] = 0.07f * static_cast<float>((static_cast<int>(i) * 11 + 1) % 15 - 7);
        }
        std::vector<int32_t> ids = {0, 1, 2, 3, 4};
        std::vector<int32_t> steps = {4, 5, 1, 5};  // pos=4, n_kv=5, n_bid=1, width=5
        std::vector<float> attn(H * D, 0.0f), gated(H * D, 0.0f);
        QsaAttnPlan plan;
        plan.shape = shape;
        plan.kv_mode = mode;
        plan.gated_output = true;
        plan.eps = 1e-6f;

        RefPools ref;
        ref.shape = &shape;
        ref.mode = mode;
        ref.page_table = table;
        ref.k_pool = f.k_pool;
        ref.v_pool = f.v_pool;
        ref.k_q = f.k_q;
        ref.v_q = f.v_q;
        ref.k_scale = f.k_scale;
        ref.v_scale = f.v_scale;
        ref_append(ref, 0, 4, 5, new_k.data(), new_v.data());

        QsaAttnArgs args;
        set_attn_args(args, f, q, q_full, new_k, new_v, ids, steps, attn, &gated, 1, cap);
        check(qsa_decode_attn(plan, args).ok(), "qsa_decode_attn append+attend succeeds (mode)");
        // Pool update matches independent append.
        if (mode == QsaKvMode::F16) {
            check(f.k_pool == ref.k_pool && f.v_pool == ref.v_pool, "decode append F16 pool bytes match reference");
        } else {
            check(f.k_q == ref.k_q && f.v_q == ref.v_q && f.k_scale == ref.k_scale && f.v_scale == ref.v_scale,
                  "decode append INT8 codes/scales match reference");
        }
        std::vector<float> expect_attn(H * D), expect_gated(H * D);
        for (int64_t h = 0; h < H; ++h) {
            const std::vector<float> row = ref_attention_row(ref, shape, h, q.data() + h * D, ids.data(), 5);
            for (int64_t d = 0; d < D; ++d) {
                expect_attn[static_cast<size_t>(h * D + d)] = row[static_cast<size_t>(d)];
                const double g = q_full[static_cast<size_t>(h * 2 * D + D + d)];
                const double sig = 1.0 / (1.0 + std::exp(-g));
                expect_gated[static_cast<size_t>(h * D + d)] = static_cast<float>(row[static_cast<size_t>(d)] * sig);
            }
        }
        check(near_vec(attn, expect_attn, 3e-5f), "decode raw attention matches direct reference (mode)");
        check(near_vec(gated, expect_gated, 3e-5f), "decode gated output = raw * sigmoid(gate) (mode)");
        // GQA must map heads 0,1 -> kv0 and 2,3 -> kv1: heads within a group share K/V but different q; the
        // reference computes that mapping, and the two KV groups must produce different output here.
        bool group_diff = false;
        for (int64_t d = 0; d < D; ++d) group_diff = group_diff || !near(attn[d], attn[2 * D + d], 1e-6f);
        check(group_diff, "decode GQA head groups use distinct KV heads (mode)");

        // --- prompt vs decode equivalence on the same multi-row chunk ---
        AttnFixture fp = make_fixture(shape, mode, pages, table);
        AttnFixture fd = make_fixture(shape, mode, pages, table);
        const int P = 4;
        std::vector<int32_t> psteps(P * kQsaStepCount, 0);
        std::vector<int32_t> pids(P * cap, 0);
        // Rows append cells 2..5 (page 0 slots 2,3; page 1 slots 0,1 -> physical pages 2 and 0).  Each row's
        // selection is its own causal prefix (so the selection content is prompt-like).
        for (int r = 0; r < P; ++r) {
            const int pos = 2 + r;
            psteps[r * kQsaStepCount + kQsaStepPos] = pos;
            psteps[r * kQsaStepCount + kQsaStepNKv] = pos + 1;
            psteps[r * kQsaStepCount + kQsaStepNBid] = (pos + 1) / 4;
            psteps[r * kQsaStepCount + kQsaStepWidth] =
                static_cast<int32_t>(std::min<int64_t>(pos + 1, shape.idx_top_k + shape.idx_block - 1));
            for (int j = 0; j <= pos; ++j) pids[r * cap + j] = j;
        }
        std::vector<float> pq(static_cast<size_t>(P * H * D)), pfull(static_cast<size_t>(P * H * 2 * D));
        for (size_t i = 0; i < pq.size(); ++i) {
            pq[i] = 0.07f * static_cast<float>((static_cast<int>(i) * 5 + 1) % 19 - 9);
            pfull[2 * i] = pq[i];
            pfull[2 * i + 1] = 0.15f * static_cast<float>((static_cast<int>(i) * 3 + 2) % 13 - 6);
        }
        std::vector<float> pk(static_cast<size_t>(P * KV * D)), pv(pk.size());
        for (size_t i = 0; i < pk.size(); ++i) {
            pk[i] = 0.08f * static_cast<float>((static_cast<int>(i) * 9 + 3) % 17 - 8);
            pv[i] = 0.06f * static_cast<float>((static_cast<int>(i) * 7 + 5) % 21 - 10);
        }
        std::vector<float> pattn(P * H * D, 0.0f), pgated(P * H * D, 0.0f);
        std::vector<float> dattn(P * H * D, 0.0f), dgated(P * H * D, 0.0f);
        QsaAttnArgs pargs, dargs;
        set_attn_args(pargs, fp, pq, pfull, pk, pv, pids, psteps, pattn, &pgated, P, cap);
        set_attn_args(dargs, fd, pq, pfull, pk, pv, pids, psteps, dattn, &dgated, P, cap);
        check(qsa_prompt_attn(plan, pargs).ok(), "qsa_prompt_attn multi-row succeeds (mode)");
        check(qsa_decode_attn(plan, dargs).ok(), "qsa_decode_attn multi-row succeeds (mode)");
        check(near_vec(pattn, dattn, 2e-5f), "prompt and decode raw attention agree on same rows (mode)");
        check(near_vec(pgated, dgated, 2e-5f), "prompt and decode gated outputs agree on same rows (mode)");
        if (mode == QsaKvMode::F16) {
            check(fp.k_pool == fd.k_pool && fp.v_pool == fd.v_pool,
                  "prompt and decode append the same F16 pool state (mode)");
        } else {
            check(fp.k_q == fd.k_q && fp.v_q == fd.v_q && fp.k_scale == fd.k_scale && fp.v_scale == fd.v_scale,
                  "prompt and decode append the same INT8 pool state (mode)");
        }
        // Compare prompt outputs to an independent direct reference over the same appended pools.
        RefPools pref;
        pref.shape = &shape;
        pref.mode = mode;
        pref.page_table = table;
        pref.k_pool = make_fixture(shape, mode, pages, table).k_pool;
        pref.v_pool = make_fixture(shape, mode, pages, table).v_pool;
        pref.k_q = make_fixture(shape, mode, pages, table).k_q;
        pref.v_q = make_fixture(shape, mode, pages, table).v_q;
        pref.k_scale = make_fixture(shape, mode, pages, table).k_scale;
        pref.v_scale = make_fixture(shape, mode, pages, table).v_scale;
        for (int r = 0; r < P; ++r)
            ref_append(pref, r, psteps[r * kQsaStepCount + kQsaStepPos], 1, pk.data(), pv.data());
        std::vector<float> expect_prompt(P * H * D, 0.0f);
        for (int r = 0; r < P; ++r) {
            const int width = psteps[r * kQsaStepCount + kQsaStepWidth];
            for (int64_t h = 0; h < H; ++h) {
                const std::vector<float> row = ref_attention_row(
                    pref, shape, h, pq.data() + (r * H + h) * D, pids.data() + r * cap, width);
                for (int64_t d = 0; d < D; ++d)
                    expect_prompt[static_cast<size_t>((r * H + h) * D + d)] = row[static_cast<size_t>(d)];
            }
        }
        check(near_vec(pattn, expect_prompt, 4e-5f), "prompt attention matches direct reference (mode)");

        // --- quiet row: width 0 outputs zeros and must not append its new K/V over cell 0 ---
        {
            AttnFixture fq = make_fixture(shape, mode, pages, table);
            std::vector<float> q1(H * D, 0.25f), q1full(H * 2 * D, 0.0f);
            for (int64_t h = 0; h < H; ++h)
                for (int64_t d = 0; d < D; ++d) {
                    q1[h * D + d] = 0.1f * static_cast<float>((h + d) % 5);
                    q1full[h * 2 * D + D + d] = 0.05f;
                }
            std::vector<float> nk(KV * D, 99.0f), nv(KV * D, -99.0f);
            std::vector<int32_t> qids(cap, 0), qsteps = {0, 1, 0, 0};
            std::vector<float> qattn(H * D, 7.0f), qgated(H * D, 7.0f);
            const auto before_k = fq.k_pool, before_v = fq.v_pool;
            const auto before_kq = fq.k_q;
            const auto before_vq = fq.v_q;
            const auto before_ks = fq.k_scale;
            const auto before_vs = fq.v_scale;
            QsaAttnArgs qargs;
            set_attn_args(qargs, fq, q1, q1full, nk, nv, qids, qsteps, qattn, &qgated, 1, cap);
            check(qsa_decode_attn(plan, qargs).ok(), "quiet attention row succeeds (mode)");
            bool zeros = true;
            for (float v : qattn) zeros = zeros && v == 0.0f;
            for (float v : qgated) zeros = zeros && v == 0.0f;
            check(zeros, "quiet attention row writes zero raw/gated outputs (mode)");
            check(fq.k_pool == before_k && fq.v_pool == before_v && fq.k_q == before_kq && fq.v_q == before_vq &&
                      fq.k_scale == before_ks && fq.v_scale == before_vs,
                  "quiet attention row does not append KV (mode)");
        }

        // --- invalid page cells are masked; all-invalid selection gives zero output ---
        {
            std::vector<int32_t> bad_table = table;
            bad_table[0] = -1;  // logical page 0 (cells 0..3) invalid; cell 4 in page 1 (valid page 0)
            AttnFixture fm = make_fixture(shape, mode, pages, bad_table);
            std::vector<float> qm(H * D, 0.1f), mfull(H * 2 * D, 0.0f);
            std::vector<float> mnew(static_cast<size_t>(KV * D), 0.2f), mv(static_cast<size_t>(KV * D), -0.1f);
            std::vector<int32_t> mids = {0, 4};  // cell0 invalid (masked), cell4 valid
            std::vector<int32_t> msteps = {4, 5, 1, 2};
            std::vector<float> matt(H * D, 0.0f), mgat(H * D, 0.0f);
            RefPools mr;
            mr.shape = &shape;
            mr.mode = mode;
            mr.page_table = bad_table;
            mr.k_pool = fm.k_pool;
            mr.v_pool = fm.v_pool;
            mr.k_q = fm.k_q;
            mr.v_q = fm.v_q;
            mr.k_scale = fm.k_scale;
            mr.v_scale = fm.v_scale;
            ref_append(mr, 0, 4, 2, mnew.data(), mv.data());
            QsaAttnArgs margs;
            set_attn_args(margs, fm, qm, mfull, mnew, mv, mids, msteps, matt, &mgat, 1, cap);
            check(qsa_decode_attn(plan, margs).ok(), "invalid-page masked attention succeeds (mode)");
            std::vector<float> expect_m(H * D);
            for (int64_t h = 0; h < H; ++h) {
                const std::vector<float> row = ref_attention_row(mr, shape, h, qm.data() + h * D, mids.data(), 2);
                for (int64_t d = 0; d < D; ++d) expect_m[h * D + d] = row[static_cast<size_t>(d)];
            }
            check(near_vec(matt, expect_m, 3e-5f), "invalid-page cell is masked out of attention (mode)");

            // All selected cells invalid -> zero output.
            AttnFixture fz = make_fixture(shape, mode, pages, bad_table);
            std::vector<int32_t> zids = {0, 1};
            std::vector<int32_t> zsteps = {4, 5, 1, 2};
            std::vector<float> zatt(H * D, 5.0f);
            QsaAttnArgs zargs;
            set_attn_args(zargs, fz, qm, mfull, mnew, mv, zids, zsteps, zatt, nullptr, 1, cap);
            check(qsa_decode_attn(plan, zargs).ok(), "all-invalid-page attention succeeds (mode)");
            bool z = true;
            for (float v : zatt) z = z && v == 0.0f;
            check(z, "all-invalid-page selection yields zero attention (mode)");
        }

        // --- page_size 1 parity (non-contiguous table) ---
        {
            QsaShape s1 = shape;
            s1.page_size = 1;
            const std::vector<int32_t> t1 = {1, 0};  // 2 logical pages -> physical 1,0
            AttnFixture f1 = make_fixture(s1, mode, 2, t1);
            std::vector<float> q1s(H * D), q1f(H * 2 * D, 0.0f), nk(KV * D), nv(KV * D);
            for (int i = 0; i < H * D; ++i) {
                q1s[i] = 0.03f * static_cast<float>(i % 7 - 3);
                q1f[2 * i] = q1s[i];
            }
            for (int i = 0; i < KV * D; ++i) {
                nk[i] = 0.05f * static_cast<float>(i % 5 - 2);
                nv[i] = 0.04f * static_cast<float>(i % 3 - 1);
            }
            std::vector<int32_t> ids1 = {0, 1};
            std::vector<int32_t> st1 = {1, 2, 0, 2};
            std::vector<float> att1(H * D, 0.0f);
            RefPools r1;
            r1.shape = &s1;
            r1.mode = mode;
            r1.page_table = t1;
            r1.k_pool = f1.k_pool;
            r1.v_pool = f1.v_pool;
            r1.k_q = f1.k_q;
            r1.v_q = f1.v_q;
            r1.k_scale = f1.k_scale;
            r1.v_scale = f1.v_scale;
            ref_append(r1, 0, 1, 2, nk.data(), nv.data());
            QsaAttnArgs a1;
            set_attn_args(a1, f1, q1s, q1f, nk, nv, ids1, st1, att1, nullptr, 1, cap);
            QsaAttnPlan plan1 = plan;
            plan1.shape = s1;
            check(qsa_decode_attn(plan1, a1).ok(), "page_size=1 attention succeeds (mode)");
            std::vector<float> exp1(H * D);
            for (int64_t h = 0; h < H; ++h) {
                const std::vector<float> row = ref_attention_row(r1, s1, h, q1s.data() + h * D, ids1.data(), 2);
                for (int64_t d = 0; d < D; ++d) exp1[h * D + d] = row[static_cast<size_t>(d)];
            }
            check(near_vec(att1, exp1, 3e-5f), "page_size=1 attention matches reference (mode)");
        }
    }
    (void) label;
}

void test_attention_refusals() {
    QsaShape shape;
    shape.n_head = 4;
    shape.n_head_kv = 2;
    shape.head_dim = 64;
    shape.n_rot = 8;
    shape.idx_n_head = 2;
    shape.idx_dim = 8;
    shape.idx_block = 4;
    shape.idx_top_k = 8;
    shape.page_size = 4;
    AttnFixture f = make_fixture(shape, QsaKvMode::F16, 4, {2, 0, 3, 1});
    std::vector<float> q(4 * 64, 0.1f), full(4 * 128, 0.0f), nk(2 * 64, 0.2f), nv(2 * 64, 0.3f), attn(4 * 64, 0.0f),
        gated(4 * 64, 0.0f);
    std::vector<int32_t> ids(8, 0), steps = {4, 5, 1, 1};
    QsaAttnPlan plan;
    plan.shape = shape;
    plan.kv_mode = QsaKvMode::F16;
    plan.gated_output = true;
    plan.eps = 1e-6f;
    QsaAttnArgs base;
    set_attn_args(base, f, q, full, nk, nv, ids, steps, attn, &gated, 1, 8);
    check(qsa_decode_attn(plan, base).ok(), "attention refusal baseline succeeds");
    // Reset fixture after baseline mutated pools.
    f = make_fixture(shape, QsaKvMode::F16, 4, {2, 0, 3, 1});
    set_attn_args(base, f, q, full, nk, nv, ids, steps, attn, &gated, 1, 8);
    {
        QsaAttnArgs a = base;
        a.pools.mode = QsaKvMode::INT8;
        check(!qsa_decode_attn(plan, a).ok(), "attention refuses pools.mode mismatch");
        QsaAttnPlan p = plan;
        p.kv_mode = static_cast<QsaKvMode>(7);
        check(!qsa_decode_attn(p, base).ok(), "attention refuses unsupported KV mode");
        p = plan;
        p.shape.n_head = 3;
        p.shape.n_head_kv = 2;
        check(!qsa_decode_attn(p, base).ok(), "attention refuses GQA head count not divisible");
        p = plan;
        p.shape.head_dim = 6;
        check(!qsa_decode_attn(p, base).ok(), "attention refuses head_dim not multiple of 4");
        p = plan;
        p.shape.page_size = 0;
        check(!qsa_decode_attn(p, base).ok(), "attention refuses page_size=0");
        p = plan;
        p.eps = -1.0f;
        check(!qsa_decode_attn(p, base).ok(), "attention refuses negative eps");
        p = plan;
        p.eps = std::numeric_limits<float>::quiet_NaN();
        check(!qsa_decode_attn(p, base).ok(), "attention refuses NaN eps");
        p = plan;
        p.gated_output = false;
        check(!qsa_decode_attn(p, base).ok(), "attention refuses gate buffers when gated_output=false");
        p = plan;
        QsaAttnArgs a2 = base;
        a2.q_full = nullptr;  // attn_gated still non-null
        check(!qsa_decode_attn(p, a2).ok(), "attention refuses attn_gated without q_full");
        a2 = base;
        a2.rows = -1;
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses negative rows");
        a2 = base;
        a2.cap = 0;
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses cap=0");
        a2 = base;
        a2.pools.v_pool = nullptr;
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses missing F16 pool pointer");
        a2 = base;
        a2.pools.page_table = nullptr;
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses missing page_table");
        a2 = base;
        a2.new_k = nullptr;
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses missing new_k");
        a2 = base;
        std::vector<int32_t> bad_steps = {4, 5, 1, 9};
        a2.steps = bad_steps.data();
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses width > cap");
        bad_steps = {4, 5, 1, -1};
        a2.steps = bad_steps.data();
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses negative width");
        bad_steps = {-1, 5, 1, 1};
        a2.steps = bad_steps.data();
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses negative active position");
        a2 = base;
        std::vector<int32_t> bad_ids(8, 0);
        bad_ids[0] = -1;
        a2.ids = bad_ids.data();
        check(!qsa_decode_attn(plan, a2).ok(), "attention refuses negative selected id");
        // INT8 head_dim must be multiple of 64.
        QsaAttnPlan pi;
        pi.shape = shape;
        pi.shape.head_dim = 32;
        pi.kv_mode = QsaKvMode::INT8;
        AttnFixture fi = make_fixture(pi.shape, QsaKvMode::F16, 4, {2, 0, 3, 1});
        QsaAttnArgs ai;
        std::vector<float> qs(4 * 32, 0.1f), nks(2 * 32, 0.2f), nvs(2 * 32, 0.3f), as(4 * 32, 0.0f);
        std::vector<int32_t> ids2(8, 0), steps2 = {0, 1, 0, 1};
        ai.q = qs.data();
        ai.new_k = nks.data();
        ai.new_v = nvs.data();
        ai.pools.mode = QsaKvMode::INT8;
        ai.pools.page_table = fi.page_table.data();
        ai.ids = ids2.data();
        ai.steps = steps2.data();
        ai.cap = 8;
        ai.attn = as.data();
        ai.rows = 1;
        check(!qsa_decode_attn(pi, ai).ok(), "attention refuses INT8 head_dim not multiple of 64");
        // rows == 0 accepted with null data pointers (upstream early return).
        QsaAttnArgs az = base;
        az.rows = 0;
        az.q = nullptr;
        az.new_k = nullptr;
        az.new_v = nullptr;
        az.ids = nullptr;
        az.steps = nullptr;
        az.attn = nullptr;
        az.attn_gated = nullptr;
        check(qsa_decode_attn(plan, az).ok() && qsa_prompt_attn(plan, az).ok(),
              "attention accepts rows=0 with null data pointers");
    }
}

void test_real_qwen4_geometry() {
    // Exact Qwen4-35B-A3B geometry from the local pack metadata:
    // qwen4exp.attention.head_count=16, head_count_kv=2, key_length=256, indexer 4 x 128, top_k=2048,
    // rope.dimension_count=64, ple etc.; idx_block=4 and page_size=4 from kernels/qsa.hpp.
    QsaShape shape;
    shape.n_head = 16;
    shape.n_head_kv = 2;
    shape.head_dim = 256;
    shape.n_rot = 64;
    shape.idx_n_head = 4;
    shape.idx_dim = 128;
    shape.idx_block = 4;
    shape.idx_top_k = 2048;
    shape.page_size = 4;

    // Indexer append at real indexer width / rotation dims (8 cells = 2 blocks).
    {
        const int D = static_cast<int>(shape.idx_dim), R = 4, nrot = 64, half = nrot / 2;
        const int max_cells = 8, ps = D;
        std::vector<float> cos_tab(max_cells * half), sin_tab(cos_tab.size());
        for (int p = 0; p < max_cells; ++p)
            for (int i = 0; i < half; ++i) {
                const float ang = 0.01f * p + 0.03f * i;
                cos_tab[p * half + i] = std::cos(ang);
                sin_tab[p * half + i] = std::sin(ang);
            }
        std::vector<float> gamma(D, 1.0f);
        std::vector<float> raw(max_cells * D);
        for (size_t i = 0; i < raw.size(); ++i)
            raw[i] = 0.05f * static_cast<float>(static_cast<int>(i % 17) - 8);
        std::vector<float> tail((R - 1) * D, 0.0f), dead(D, 0.0f), pooled(static_cast<size_t>((max_cells / R + 2) * ps), 0.0f);
        std::vector<int32_t> bp(1, 0);
        QsaIndexPlan ip;
        ip.shape = shape;
        ip.eps = 1e-6f;
        ip.idx_k_norm = gamma.data();
        QsaIndexArgs ia;
        ia.raw_k = raw.data();
        ia.cos_tab = cos_tab.data();
        ia.sin_tab = sin_tab.data();
        ia.buffers.tail = tail.data();
        ia.buffers.dead = dead.data();
        ia.buffers.pooled = pooled.data();
        ia.buffers.pooled_stride = ps;
        ia.buffers.block_pos = bp.data();
        ia.buffers.max_cells = max_cells;
        ia.rows = max_cells;
        check(qsa_index_append(ip, ia).ok(), "real A3B geometry index append succeeds");
        check(bp[0] == 4, "real A3B geometry block_pos after 2 completed blocks");
        bool finite = true;
        for (float v : dead) finite = finite && std::isfinite(v);
        for (size_t i = 0; i < static_cast<size_t>(2 * ps); ++i) finite = finite && std::isfinite(pooled[i]);
        check(finite, "real A3B geometry index pooled/dead keys are finite");
    }

    // Attention at real 16 heads / 2 KV / 256 head_dim with non-contiguous 2-page table, both KV modes.
    for (QsaKvMode mode : {QsaKvMode::F16, QsaKvMode::INT8}) {
        const std::vector<int32_t> table = {1, 0};
        AttnFixture f = make_fixture(shape, mode, 2, table);
        const int64_t D = shape.head_dim, H = shape.n_head, KV = shape.n_head_kv;
        std::vector<float> q(static_cast<size_t>(H * D));
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.02f * static_cast<float>(static_cast<int>(i % 19) - 9);
        std::vector<float> full(static_cast<size_t>(H * 2 * D), 0.0f);
        for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < D; ++d) {
                full[static_cast<size_t>(h * 2 * D + d)] = q[static_cast<size_t>(h * D + d)];
                full[static_cast<size_t>(h * 2 * D + D + d)] = 0.1f * static_cast<float>((h + d) % 7 - 3);
            }
        std::vector<float> nk(static_cast<size_t>(KV * D)), nv(static_cast<size_t>(KV * D));
        for (size_t i = 0; i < nk.size(); ++i) {
            nk[i] = 0.06f * static_cast<float>(static_cast<int>(i % 13) - 6);
            nv[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
        }
        std::vector<int32_t> ids = {0, 1, 2, 3};
        std::vector<int32_t> steps = {3, 4, 1, 4};  // append at cell 3, attend cells 0..3
        const int cap = 4;
        std::vector<float> attn(H * D, 0.0f), gated(H * D, 0.0f);
        QsaAttnPlan plan;
        plan.shape = shape;
        plan.kv_mode = mode;
        plan.gated_output = true;
        plan.eps = 1e-6f;
        RefPools rp;
        rp.shape = &shape;
        rp.mode = mode;
        rp.page_table = table;
        rp.k_pool = f.k_pool;
        rp.v_pool = f.v_pool;
        rp.k_q = f.k_q;
        rp.v_q = f.v_q;
        rp.k_scale = f.k_scale;
        rp.v_scale = f.v_scale;
        ref_append(rp, 0, 3, 4, nk.data(), nv.data());
        QsaAttnArgs args;
        set_attn_args(args, f, q, full, nk, nv, ids, steps, attn, &gated, 1, cap);
        check(qsa_decode_attn(plan, args).ok(), "real A3B geometry attention succeeds");
        std::vector<float> exp(H * D), exp_gated(H * D);
        for (int64_t h = 0; h < H; ++h) {
            const std::vector<float> row =
                ref_attention_row(rp, shape, h, q.data() + h * D, ids.data(), 4);
            for (int64_t d = 0; d < D; ++d) {
                exp[static_cast<size_t>(h * D + d)] = row[static_cast<size_t>(d)];
                const double g = full[static_cast<size_t>(h * 2 * D + D + d)];
                exp_gated[static_cast<size_t>(h * D + d)] =
                    static_cast<float>(row[static_cast<size_t>(d)] * (1.0 / (1.0 + std::exp(-g))));
            }
        }
        check(near_vec(attn, exp, 4e-5f), "real A3B geometry attention matches reference");
        check(near_vec(gated, exp_gated, 4e-5f), "real A3B geometry gated output matches reference");
    }
}

void test_attention() {
    test_attention_one_mode(QsaKvMode::F16, "F16");
    test_attention_one_mode(QsaKvMode::INT8, "INT8");
    test_attention_refusals();
}

}  // namespace

int main() {
    test_index_append();
    test_select();
    test_attention();
    test_real_qwen4_geometry();
    if (fails == 0) {
        std::printf("qwen4exp_backend_ext_qsa_host_test: ok\n");
        return 0;
    }
    std::printf("qwen4exp_backend_ext_qsa_host_test: %d failure(s)\n", fails);
    return 1;
}
