// tests/backend/zha_test.cpp - host unit tests for the ZHA API layout/formulas/restrictions and host reference.
//
// Covers row/summary/scratch/leaf formulas, validation refusals (explicit Result instead of exceptions), capability
// flags and a host double-precision reference simulation of summary recomputation (rebuild after restore).
// The CUDA kernels and ZhaCache lifecycle are exercised by inferrum_zha_gpu_test on a real GPU.
#include "zha_reference.hpp"

#include "basalt/backend/stages/zha.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::backend;
namespace ref = basalt::backend::zha::testref;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() {
        s ^= s << 7;
        s ^= s >> 9;
        return static_cast<uint32_t>(s >> 16);
    }
    int range(int lo, int hi) {  // inclusive
        return lo + static_cast<int>(next() % static_cast<uint32_t>(hi - lo + 1));
    }
};

void fill_random_row(uint8_t* row, bool ink, int heads, Rng& rng) {
    std::memset(row, 0, static_cast<size_t>(zha::row_bytes(ink, heads)));
    for (int h = 0; h < heads; ++h) {
        int8_t codes[128];
        for (int d = 0; d < 128; ++d) codes[d] = static_cast<int8_t>(rng.range(-40, 40));
        const double s0 = std::ldexp(1.0 + 0.25 * rng.range(0, 3), rng.range(-2, 1));
        const double s1 = std::ldexp(1.0 + 0.25 * rng.range(0, 3), rng.range(-2, 1));
        ref::write_head(row, ink, heads, h, codes, ref::double_to_half_bits(s0), ref::double_to_half_bits(s1));
    }
}

void run_formula_tests() {
    using namespace zha;
    check(kChunk == 64 && kRecent == 1024 && kRing == 1088 && kMaxRows == 8192, "donor constants");
    check(kSummaryGroup == 16 && kHeadDim == 128 && kMaxHeads == 8, "group/head constants");
    check(kMinContext == 1024 && kMaxContext == (1 << 20), "context limits");
    check(std::abs(kSummaryLogWeight - 4.15888308336) < 1e-6, "ln(64) constant");

    // row_bytes and summary_step
    check(row_bytes(true, 8) == 1152 && row_bytes(true, 1) == 144, "Inkling row bytes");
    check(row_bytes(false, 2) == 272 && row_bytes(false, 1) == 144, "Muse row bytes");
    check(row_bytes(false, 8) == 1056, "Muse row bytes 8 heads");
    for (int h = 1; h <= 8; ++h) {
        const int expect_step = ((h * 128 * 2 / 64) + 15) & ~15;
        check(summary_step(h) == expect_step, "summary_step formula");
    }
    check(summary_step(8) == 32 && summary_step(2) == 16, "summary_step Inkling/Muse");
    check(summary_chunk_bytes(8) == 2048 && summary_chunk_bytes(2) == 1024, "summary chunk bytes");

    // exact sizes documented in RESEARCH/novel-zha-drafters.md and docs/oldgpu/ZHA.md
    check(scratch_bytes(true, 8, 8) == 41469952ull, "Inkling scratch bytes 8 layers");
    check(scratch_bytes(false, 2, 13) == 12799232ull, "Muse scratch bytes 13 layers");
    check(leaf_bytes(true, 8, 8, 65536) == 1152ull * 1024 * 1024, "Inkling leaves 64k");
    check(leaf_bytes(false, 2, 13, 65536) == 442ull * 1024 * 1024, "Muse leaves 64k");
    check(summary_pool_bytes(8, 8, 65536) == 32ull * 1024 * 1024, "Inkling summary pool 64k");
    check(summary_pool_bytes(2, 13, 65536) == 26ull * 1024 * 1024, "Muse summary pool 64k");
    check(leaf_bytes(true, 8, 8, 1 << 20) == 18ull * 1024 * 1024 * 1024, "Inkling leaves 1M = 18 GiB");

    // leaf layouts: Inkling layer-major vs Muse interleaved [token][layer][K/V]
    {
        const LeafLayout a = leaf_layout(true, 8, 8, 65536, 0);
        const LeafLayout b = leaf_layout(true, 8, 8, 65536, 1);
        check(a.row == 1152 && a.stride == 1152 && a.span == 65536ll * 1152, "Inkling layout row/stride/span");
        check(a.k_offset == 0 && a.v_offset == a.span, "Inkling bind0 K/V offset");
        check(b.k_offset == 2 * a.span && b.v_offset == 3 * a.span, "Inkling bind1 K/V offset");
    }
    {
        const LeafLayout a = leaf_layout(false, 2, 13, 65536, 0);
        const LeafLayout b = leaf_layout(false, 2, 13, 65536, 1);
        check(a.row == 272 && a.stride == 2 * 13 * 272 && a.span == 272, "Muse layout row/stride/span");
        check(a.k_offset == 0 && a.v_offset == 272, "Muse bind0 K/V offset");
        check(b.k_offset == 544 && b.v_offset == 816, "Muse bind1 K/V offset (interleaved)");
    }

    // completed chunks for rebuild
    check(completed_chunks(-1) == 0 && completed_chunks(0) == 0 && completed_chunks(63) == 0, "chunks < 64");
    check(completed_chunks(64) == 1 && completed_chunks(127) == 1 && completed_chunks(128) == 2, "chunk boundaries");
    check(completed_chunks(2176) == 34 && completed_chunks(1 << 20) == 16384, "large completed chunks");
}

void run_restriction_tests() {
    using namespace zha;
    // config validation
    {
        ZhaConfig cfg;
        cfg.ink = true;
        cfg.heads = 8;
        cfg.slots = 8;
        cfg.layers = 8;
        cfg.context = 65536;
        cfg.available = leaf_bytes(true, 8, 8, 65536);
        check(validate_config(cfg).ok(), "valid Inkling config accepted");

        ZhaConfig bad = cfg;
        bad.context = 1023;
        Result r = validate_config(bad);
        check(!r.ok() && contains(r.message, "1024..1048576"), "context < 1024 refused explicitly");
        bad.context = (1 << 20) + 1;
        r = validate_config(bad);
        check(!r.ok() && contains(r.message, "1024..1048576"), "context > 1M refused explicitly");
        bad = cfg;
        bad.context = 1024;
        check(validate_config(bad).ok(), "context 1024 accepted");
        bad.context = 1 << 20;
        bad.available = UINT64_MAX;
        check(validate_config(bad).ok(), "context 1M accepted");
        bad = cfg;
        bad.heads = 0;
        check(!validate_config(bad).ok() && contains(validate_config(bad).message, "1..8"), "heads 0 refused");
        bad.heads = 9;
        check(!validate_config(bad).ok(), "heads 9 refused");
        bad = cfg;
        bad.layers = 0;
        check(!validate_config(bad).ok(), "layers 0 refused");
        bad = cfg;
        bad.slots = 7;
        check(!validate_config(bad).ok() && contains(validate_config(bad).message, "slots"), "slots<layers refused");
        bad = cfg;
        bad.available = cfg.available - 1;
        Result budget = validate_config(bad);
        check(!budget.ok() && contains(budget.message, "pinned RAM"), "available budget refusal");
        bad.available = cfg.available;
        check(validate_config(bad).ok(), "available equal to leaf bytes accepted");
        bad.ink = false; bad.heads = 2; bad.layers = 13; bad.slots = 13;
        bad.context = 65536;
        bad.available = leaf_bytes(false, 2, 13, 65536);
        check(validate_config(bad).ok(), "valid Muse config accepted");
    }

    // rows validation: explicit Result instead of donor throw
    {
        check(!validate_rows(0).ok() && contains(validate_rows(0).message, "8192"), "rows 0 refused");
        check(!validate_rows(-5).ok(), "rows negative refused");
        Result over = validate_rows(kMaxRows + 1);
        check(!over.ok() && contains(over.message, "8192") && contains(over.message, "split"),
              "rows > 8192 explicit chunking refusal");
        check(validate_rows(1).ok() && validate_rows(kMaxRows).ok(), "rows 1..8192 accepted");
    }

    // device-position validation (host-side bounds/contiguity helper called after readback)
    {
        const int32_t good[] = {0, 1, 2, 3};
        check(validate_positions(good, 4, 1024).ok(), "contiguous positions accepted");
        const int32_t tail[] = {1020, 1021, 1022, 1023};
        check(validate_positions(tail, 4, 1024).ok(), "positions ending at context-1 accepted");
        const int32_t neg[] = {-1};
        Result r = validate_positions(neg, 1, 1024);
        check(!r.ok() && contains(r.message, "out of range"), "negative position refused explicitly");
        const int32_t over[] = {1024};
        r = validate_positions(over, 1, 1024);
        check(!r.ok() && contains(r.message, "out of range"), "position >= context refused explicitly");
        const int32_t span_over[] = {1023, 1024};
        r = validate_positions(span_over, 2, 1024);
        check(!r.ok() && contains(r.message, "out of range"), "row run crossing context refused explicitly");
        const int32_t noncontig[] = {10, 11, 13};
        r = validate_positions(noncontig, 3, 1024);
        check(!r.ok() && contains(r.message, "consecutive"), "non-contiguous positions refused explicitly");
        const int32_t backwards[] = {10, 9};
        check(!validate_positions(backwards, 2, 1024).ok(), "backwards positions refused");
        check(!validate_positions(nullptr, 1, 1024).ok(), "null positions refused");
        check(!validate_positions(good, 0, 1024).ok() && !validate_positions(good, kMaxRows + 1, 1024).ok(),
              "position rows limit enforced");
        check(!validate_positions(good, 4, kMinContext - 1).ok(), "invalid position context refused");
    }

    // bind validation: summary_step must match the formula exactly
    {
        alignas(16) uint8_t ks[16], vs[16];
        check(validate_bind(8, ks, vs, summary_step(8)).ok(), "bind step 32 accepted for 8 heads");
        check(validate_bind(2, ks, vs, summary_step(2)).ok(), "bind step 16 accepted for 2 heads");
        Result wrong = validate_bind(8, ks, vs, summary_step(8) + 16);
        check(!wrong.ok() && contains(wrong.message, "summary_step"), "bind mismatched pooled step refused");
        check(!validate_bind(8, nullptr, vs, summary_step(8)).ok(), "null ks refused");
        check(!validate_bind(8, ks, nullptr, summary_step(8)).ok(), "null vs refused");
        check(!validate_bind(8, ks, ks, summary_step(8)).ok(), "aliased ks/vs refused");
        check(!validate_bind(0, ks, vs, 16).ok() && !validate_bind(9, ks, vs, 48).ok(), "bind heads limits");
    }

    // rebuild validation
    {
        check(validate_rebuild(0, 65536).ok() && validate_rebuild(65536, 65536).ok(), "rebuild bounds accepted");
        Result neg = validate_rebuild(-1, 65536);
        check(!neg.ok() && contains(neg.message, "0..context"), "rebuild negative refused");
        check(!validate_rebuild(65537, 65536).ok(), "rebuild > context refused");
    }

    // query/layer validation
    {
        alignas(16) uint8_t k[16], v[16], ks[16], vs[16], stage[16], tail[16];
        int32_t tags[4] = {};
        ZhaLayer layer;
        check(layer.owner_generation == 0, "ZhaLayer default owner_generation is unowned/zero");
        layer.k = k; layer.v = v; layer.ks = ks; layer.vs = vs; layer.stage = stage; layer.tail = tail;
        layer.tags = tags;
        layer.heads = 8;
        layer.ink = true;
        layer.row = row_bytes(true, 8);
        layer.stride = layer.row;
        layer.summary_stride = summary_step(8) * kChunk;

        float q[1] = {};
        float out[1] = {};
        int32_t pos[1] = {};
        ZhaQuery query;
        query.pos = pos;
        query.q = q;
        query.heads = 16;
        query.scale = 1.0f;
        query.out = out;
        check(validate_query(layer, query, 1).ok(), "valid Inkling layer/query accepted");

        ZhaQuery bad = query;
        bad.heads = 12;  // not a multiple of 8
        check(!validate_query(layer, bad, 1).ok(), "query heads not multiple of KV heads refused");
        bad = query;
        bad.heads = 0;
        check(!validate_query(layer, bad, 1).ok(), "query heads 0 refused");
        bad = query;
        bad.out = nullptr;
        check(!validate_query(layer, bad, 1).ok(), "missing out+bf16 refused");
        int32_t dummy_bf16[1] = {};
        bad.bf16 = dummy_bf16;
        check(validate_query(layer, bad, 1).ok(), "bf16-only output accepted");
        bad = query;
        bad.pos = nullptr;
        check(!validate_query(layer, bad, 1).ok(), "null pos refused");
        bad = query;
        bad.scale = std::nanf("");
        check(!validate_query(layer, bad, 1).ok(), "NaN scale refused");
        bad = query;
        bad.rel = q;
        check(!validate_query(layer, bad, 1).ok(), "rel without table refused");
        bad.table = q;
        check(validate_query(layer, bad, 1).ok(), "rel+table accepted");
        bad = query;
        bad.gate = q;
        bad.ld = 16 * 128 - 1;
        check(!validate_query(layer, bad, 1).ok(), "gate ld too small refused");
        bad.ld = 16 * 128;
        check(validate_query(layer, bad, 1).ok(), "gate ld exact accepted");
        check(!validate_query(layer, query, 0).ok() && !validate_query(layer, query, kMaxRows + 1).ok(),
              "query rows limits enforced");

        ZhaLayer bad_layer = layer;
        bad_layer.row = row_bytes(true, 8) - 16;
        check(!validate_query(bad_layer, query, 1).ok(), "bad layer row refused");
        bad_layer = layer;
        bad_layer.stride = layer.row * 2;
        check(!validate_query(bad_layer, query, 1).ok(), "Inkling stride mismatch refused");
        bad_layer = layer;
        bad_layer.ink = false;
        bad_layer.row = row_bytes(false, 8);
        bad_layer.stride = 2 * bad_layer.row;
        bad_layer.summary_stride = summary_step(8) * kChunk;
        check(validate_query(bad_layer, query, 1).ok(), "valid Muse layer accepted");
        bad_layer.stride = bad_layer.row;
        check(!validate_query(bad_layer, query, 1).ok(), "Muse stride must be 2*layers*row");
        bad_layer = layer;
        bad_layer.summary_stride += 16;
        check(!validate_query(bad_layer, query, 1).ok(), "bad summary_stride refused");
        bad_layer = layer;
        bad_layer.tags = nullptr;
        check(!validate_query(bad_layer, query, 1).ok(), "unbound layer refused");
    }

    // capability flags
    {
        const ZhaCaps caps = base_caps();
        check(caps.has(ZhaCap::Implementation), "caps implementation");
        check(caps.has(ZhaCap::OptIn) && caps.has(ZhaCap::Lossy), "caps opt-in + lossy");
        check(caps.has(ZhaCap::MappedHostRequired), "caps mapped host required");
        check(!caps.has(ZhaCap::Available) && !caps.has(ZhaCap::MappedHostSupported) &&
                  !caps.has(ZhaCap::Portable),
              "static caps do not claim runtime availability/portability");
        check(caps.has(ZhaCap::SingleGpu) && caps.has(ZhaCap::SingleSession) && caps.has(ZhaCap::SingleSlot) &&
                  caps.has(ZhaCap::RequiresSpecZero),
              "caps single GPU/session/slot/spec0 restrictions");
        check(caps.has(ZhaCap::SupportsRebuild) && caps.has(ZhaCap::CallerPromptChunking),
              "caps rebuild + caller prompt chunking");
        check(caps.has(ZhaCap::SupportsBf16Output) && caps.has(ZhaCap::SupportsRelativeBias) &&
                  caps.has(ZhaCap::SupportsSink) && caps.has(ZhaCap::SupportsGate),
              "caps optional query features");
        check(caps.max_rows == kMaxRows && caps.max_heads == kMaxHeads && caps.head_dim == kHeadDim &&
                  caps.chunk == kChunk && caps.recent == kRecent && caps.ring == kRing &&
                  caps.summary_group == kSummaryGroup && caps.min_context == kMinContext &&
                  caps.max_context == kMaxContext,
              "caps limits");
    }
}

void run_reference_rebuild_test() {
    using namespace zha;
    // half helper sanity (exact values)
    check(ref::double_to_half_bits(1.0) == 0x3c00u && ref::half_to_double(0x3c00u) == 1.0, "half 1.0");
    check(ref::double_to_half_bits(-0.5) == 0xb800u && ref::half_to_double(0xb800u) == -0.5, "half -0.5");
    check(ref::double_to_half_bits(0.0) == 0 && ref::half_to_double(0) == 0.0, "half zero");
    check(ref::double_to_half_bits(0.5) == 0x3800u, "half 0.5");

    // row code/scale layout round-trip for both native layouts
    for (int layout = 0; layout < 2; ++layout) {
        const bool ink = layout == 0;
        const int heads = ink ? 8 : 2;
        const int row = row_bytes(ink, heads);
        std::vector<uint8_t> bytes(static_cast<size_t>(row), 0);
        int8_t codes[128];
        for (int d = 0; d < 128; ++d) codes[d] = static_cast<int8_t>((d * 7) % 23 - 11);
        const uint16_t s0 = ref::double_to_half_bits(0.5);
        const uint16_t s1 = ref::double_to_half_bits(2.0);
        ref::write_head(bytes.data(), ink, heads, 0, codes, s0, s1);
        check(ref::scale_offset(ink, heads, 0, 0) == (ink ? 128 : heads * 128), "scale offset group 0");
        check(ref::scale_offset(ink, heads, 0, 1) == (ink ? 130 : heads * 128 + 2), "scale offset group 1");
        bool ok = true;
        for (int d = 0; d < 128; ++d) {
            const double expect = static_cast<double>(codes[d]) * (d < 64 ? 0.5 : 2.0);
            if (ref::decode_code(bytes.data(), ink, heads, 0, d) != expect) ok = false;
        }
        check(ok, "row layout decode round-trip (Inkling and Muse layouts)");
        check(ref::code_offset(ink, 0, 127) == (ink ? 127 : 127), "code offset head0");
    }

    // Random realistic fixture: summary means round to fp16, rebuild from leaves restores stale summaries and output.
    const bool ink = true;
    const int heads = 2;
    const int q_heads = 4;
    const int n = 2112;  // 33 chunks; includes a partial 16-chunk summary group and ring wrap positions
    const int row = row_bytes(ink, heads);
    const int stride = row;  // single-layer Inkling layout
    Rng rng;
    std::vector<uint8_t> kbuf(static_cast<size_t>(n) * stride, 0);
    std::vector<uint8_t> vbuf(static_cast<size_t>(n) * stride, 0);
    for (int t = 0; t < n; ++t) {
        fill_random_row(kbuf.data() + static_cast<size_t>(t) * stride, ink, heads, rng);
        fill_random_row(vbuf.data() + static_cast<size_t>(t) * stride, ink, heads, rng);
    }
    ref::RefRows rows{kbuf.data(), vbuf.data(), stride, row, heads, ink};

    // verify summarize_chunks against an independent direct mean (already fp16 rounded)
    ref::RefSummaries sums;
    ref::summarize_chunks(rows, 3, sums);
    bool summary_ok = true;
    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < 128; d += 17) {
                double sk = 0.0, sv = 0.0;
                for (int t = 0; t < 64; ++t) {
                    sk += rows.kval(c * 64 + t, h, d);
                    sv += rows.vval(c * 64 + t, h, d);
                }
                const double ek = ref::half_to_double(ref::double_to_half_bits(sk / 64.0));
                const double ev = ref::half_to_double(ref::double_to_half_bits(sv / 64.0));
                if (sums.kchunk(c)[h * 128 + d] != ek || sums.vchunk(c)[h * 128 + d] != ev) summary_ok = false;
            }
        }
    }
    check(summary_ok, "host summarize matches fp16-rounded chunk means");

    // Build a row batch at positions 2104..2111 (far=17: one full 16-chunk group + partial group, ring wrap).
    const int nrows = 8;
    std::vector<int> positions(nrows);
    for (int i = 0; i < nrows; ++i) positions[i] = n - nrows + i;
    std::vector<double> q(static_cast<size_t>(nrows) * q_heads * 128);
    for (double& x : q) x = (static_cast<double>(rng.range(-100, 100)) / 100.0) * 0.05;
    ref::RefAttendArgs a;
    a.q = q.data();
    a.q_heads = q_heads;
    a.scale = 1.0 / std::sqrt(128.0);
    std::vector<double> out_clean(static_cast<size_t>(nrows) * q_heads * 128);

    // Clean full-context summaries (as rebuild(n) computes them).
    ref::RefSummaries clean;
    ref::summarize_chunks(rows, static_cast<int>(completed_chunks(n)), clean);
    for (int r = 0; r < nrows; ++r) {
        ref::attend_row(rows, clean, positions[static_cast<size_t>(r)],
                        q.data() + static_cast<size_t>(r) * q_heads * 128, a, r,
                        out_clean.data() + static_cast<size_t>(r) * q_heads * 128);
    }
    bool finite = true;
    for (double v : out_clean) {
        if (!std::isfinite(v)) finite = false;
    }
    check(finite, "generic reference output finite");

    // Simulate a restored session with stale/corrupt summaries in VRAM, then rebuild from leaves at positions=n.
    ref::RefSummaries state;
    state.chunks = clean.chunks;
    state.heads = clean.heads;
    state.k.assign(clean.k.size(), 0.75);
    state.v.assign(clean.v.size(), -0.25);
    std::vector<double> out_stale(out_clean.size());
    for (int r = 0; r < nrows; ++r) {
        ref::attend_row(rows, state, positions[static_cast<size_t>(r)],
                        q.data() + static_cast<size_t>(r) * q_heads * 128, a, r,
                        out_stale.data() + static_cast<size_t>(r) * q_heads * 128);
    }
    double stale_diff = 0.0;
    for (size_t i = 0; i < out_clean.size(); ++i) stale_diff = std::max(stale_diff, std::abs(out_clean[i] - out_stale[i]));
    check(stale_diff > 1e-4, "stale summaries change attention output (test not vacuous)");

    check(validate_rebuild(n, 4096).ok() && !validate_rebuild(-1, 4096).ok(), "rebuild validation boundaries");
    const int rebuilt_chunks = static_cast<int>(completed_chunks(n));
    check(rebuilt_chunks == 33, "rebuild chunk count at n=2112");
    ref::summarize_chunks(rows, rebuilt_chunks, state);  // rebuild writes all completed chunks from leaves
    check(state.k == clean.k && state.v == clean.v, "rebuild restores summaries exactly from leaves");
    std::vector<double> out_rebuilt(out_clean.size());
    for (int r = 0; r < nrows; ++r) {
        ref::attend_row(rows, state, positions[static_cast<size_t>(r)],
                        q.data() + static_cast<size_t>(r) * q_heads * 128, a, r,
                        out_rebuilt.data() + static_cast<size_t>(r) * q_heads * 128);
    }
    double rebuilt_diff = 0.0;
    for (size_t i = 0; i < out_clean.size(); ++i) {
        rebuilt_diff = std::max(rebuilt_diff, std::abs(out_clean[i] - out_rebuilt[i]));
    }
    check(rebuilt_diff == 0.0, "attention output identical after rebuild from leaves");

    // Partial rebuild: positions=20*64+17 -> only floor(positions/64)=20 chunks completed.
    check(completed_chunks(20 * 64 + 17) == 20, "partial chunk completed count");
    ref::RefSummaries partial;
    ref::summarize_chunks(rows, 20, partial);
    check(partial.k.size() == clean.k.size() / clean.chunks * 20, "partial rebuild summary count");

    // Donor synthetic analytic reference sanity (constant channels, sensible range)
    double v0 = ref::donor_constant_reference(2175, 0);
    check(std::isfinite(v0) && v0 > -5.0 && v0 < 5.0, "donor synthetic analytic reference finite/in-range");
}

}  // namespace

int run_zha_test() {
    fails = 0;
    run_formula_tests();
    run_restriction_tests();
    run_reference_rebuild_test();
    if (!fails) std::printf("zha host test: PASS (formulas, restrictions, reference rebuild)\n");
    return fails ? 1 : 0;
}

int main() { return run_zha_test(); }
