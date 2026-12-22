// tests/backend/zha_gpu_test.cu - GPU implementation test for the old-GPU ZHA extension.
//
// Ports the Basalt-Ada donor zha_test.cpp constant-channel synthetic checks (Inkling + Muse layouts, 128-row batch,
// single-row replay) and adds random realistic-channel parity, optional relative-bias/sink/gate/bf16 branches,
// restore/rebuild from leaves, caller-side prompt chunking, extension-table lifecycle and explicit error checks.
// Skips with exit code 77 when no CUDA device is present. Not a model-quality or speed benchmark.
#include "zha_reference.hpp"

#include "basalt/backend/stages/zha.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::backend;
namespace z = basalt::backend::zha;
namespace ref = basalt::backend::zha::testref;

namespace {

int fails = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        ++fails;
    }
}

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

struct Rng {
    uint64_t s = 0x123456789abcdefull;
    uint32_t next() {
        s ^= s << 7;
        s ^= s >> 9;
        return static_cast<uint32_t>(s >> 16);
    }
    int range(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<uint32_t>(hi - lo + 1)); }
    double uniform(double lo, double hi) {
        return lo + (hi - lo) * (static_cast<double>(next() & 0xffffu) / 65535.0);
    }
};

void fill_random_row(uint8_t* row, bool ink, int heads, Rng& rng) {
    std::memset(row, 0, static_cast<size_t>(z::row_bytes(ink, heads)));
    for (int h = 0; h < heads; ++h) {
        int8_t codes[128];
        for (int d = 0; d < 128; ++d) codes[d] = static_cast<int8_t>(rng.range(-40, 40));
        const double s0 = std::ldexp(1.0 + 0.25 * rng.range(0, 3), rng.range(-2, 1));
        const double s1 = std::ldexp(1.0 + 0.25 * rng.range(0, 3), rng.range(-2, 1));
        ref::write_head(row, ink, heads, h, codes, ref::double_to_half_bits(s0), ref::double_to_half_bits(s1));
    }
}

// Host pointer corresponding to a device-visible mapped leaf pointer.
uint8_t* host_leaf_ptr(z::ZhaCache& cache, uint8_t* dev_ptr) {
    const ptrdiff_t off = dev_ptr - cache.leaf_device();
    return cache.leaf_host() + off;
}

struct ConstantFixture {
    int heads = 0, qh = 0, row = 0, step = 0;
    z::ZhaCache cache;
    uint8_t* summary_pool = nullptr;
    z::ZhaLayer layer;
    int32_t* dpos = nullptr;
    float* dq = nullptr;
    float* dout = nullptr;
    int n = 0, rows = 0;

    bool init(bool ink) {
        heads = ink ? 8 : 2;
        qh = ink ? 24 : 8;
        n = 2176;
        rows = 128;
        row = z::row_bytes(ink, heads);
        step = z::summary_step(heads);
        z::ZhaConfig cfg;
        cfg.ink = ink;
        cfg.heads = heads;
        cfg.slots = 1;
        cfg.layers = 1;
        cfg.context = n;
        cfg.available = UINT64_MAX;
        std::string err;
        Result r = cache.init(cfg);
        if (!r.ok()) {
            std::fprintf(stderr, "ZHA init failed: %s\n", r.message.c_str());
            return false;
        }
        const size_t arr = static_cast<size_t>(n) * static_cast<size_t>(step);
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&summary_pool), 2 * arr), "cudaMalloc summary pool");
        r = cache.bind(0, summary_pool, summary_pool + arr, step, layer);
        if (!r.ok()) {
            std::fprintf(stderr, "ZHA bind failed: %s\n", r.message.c_str());
            return false;
        }
        // Fill leaves with donor constant-channel codes and fp16 scale 1.0 in the model-native layouts.
        uint8_t* hk = host_leaf_ptr(cache, layer.k);
        uint8_t* hv = host_leaf_ptr(cache, layer.v);
        for (int t = 0; t < n; ++t) {
            uint8_t* rk = hk + static_cast<size_t>(t) * layer.stride;
            uint8_t* rv = hv + static_cast<size_t>(t) * layer.stride;
            std::memset(rk, 0, static_cast<size_t>(row));
            std::memset(rv, 0, static_cast<size_t>(row));
            for (int h = 0; h < heads; ++h) {
                int8_t kc[128], vc[128];
                for (int d = 0; d < 128; ++d) {
                    kc[d] = static_cast<int8_t>(ref::donor_code(t, h, false));
                    vc[d] = static_cast<int8_t>(ref::donor_code(t, h, true));
                }
                ref::write_head(rk, ink, heads, h, kc, 0x3c00u, 0x3c00u);
                ref::write_head(rv, ink, heads, h, vc, 0x3c00u, 0x3c00u);
            }
        }
        check_cuda(cudaDeviceSynchronize(), "sync filled leaves");
        // Positions n-rows..n-1, unit query on channel 0 for every query head (donor zha_test).
        std::vector<int32_t> pos(rows);
        for (int i = 0; i < rows; ++i) pos[i] = n - rows + i;
        std::vector<float> q(static_cast<size_t>(rows) * qh * 128, 0.0f);
        for (size_t i = 0; i < q.size(); i += 128) q[i] = 1.0f;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dpos), pos.size() * sizeof(int32_t)), "cudaMalloc pos");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dq), q.size() * sizeof(float)), "cudaMalloc q");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dout), q.size() * sizeof(float)), "cudaMalloc out");
        check_cuda(cudaMemcpy(dpos, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy pos");
        check_cuda(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "copy q");
        return true;
    }

    void cleanup() {
        if (dpos) cudaFree(dpos);
        if (dq) cudaFree(dq);
        if (dout) cudaFree(dout);
        if (summary_pool) cudaFree(summary_pool);
        (void)cache.release();
        dpos = nullptr; dq = nullptr; dout = nullptr; summary_pool = nullptr;
    }
};

double run_constant_layout(bool ink) {
    ConstantFixture f;
    if (!f.init(ink)) {
        ++fails;
        return 1e9;
    }
    z::ZhaQuery query;
    query.pos = f.dpos;
    query.q = f.dq;
    query.heads = f.qh;
    query.scale = 1.0f;
    query.out = f.dout;

    // Donor test: rebuild summaries at n-rows, then 128-row attend.
    Result r = f.cache.rebuild(f.n - f.rows, nullptr);
    check(r.ok(), "constant rebuild(n-rows)");
    r = f.cache.attend(f.layer, query, f.rows, nullptr);
    check(r.ok(), "constant attend rows=128");
    check_cuda(cudaDeviceSynchronize(), "constant attend sync");
    std::vector<float> batch(static_cast<size_t>(f.rows) * f.qh * 128);
    check_cuda(cudaMemcpy(batch.data(), f.dout, batch.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy batch out");

    double worst = 0.0;
    bool finite = true;
    for (int i = 0; i < f.rows; ++i) {
        for (int j = 0; j < f.qh; ++j) {
            const double expected = ref::donor_constant_reference(f.n - f.rows + i, j / (f.qh / f.heads));
            for (int d = 0; d < 128; ++d) {
                const float got = batch[(static_cast<size_t>(i) * f.qh + j) * 128 + d];
                if (!std::isfinite(got)) finite = false;
                worst = std::max(worst, std::abs(static_cast<double>(got) - expected));
            }
        }
    }
    check(finite, "constant batch output finite");
    const bool ref_ok = worst < 1e-5;
    std::printf("zha_gpu %s constant n=%d rows=%d: max_abs=%.8g tol=1e-5 %s\n", ink ? "inkling2" : "museglimmer",
                f.n, f.rows, worst, ref_ok ? "PASS" : "FAIL");
    check(ref_ok, "constant synthetic reference max_abs < 1e-5");

    // Single-row replay equals the last row of the 128-row batch.
    z::ZhaQuery one = query;
    one.pos = f.dpos + f.rows - 1;
    r = f.cache.attend(f.layer, one, 1, nullptr);
    check(r.ok(), "constant single-row replay");
    check_cuda(cudaDeviceSynchronize(), "replay sync");
    std::vector<float> replay(static_cast<size_t>(f.qh) * 128);
    check_cuda(cudaMemcpy(replay.data(), f.dout, replay.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy replay");
    bool equal = true;
    double replay_diff = 0.0;
    for (size_t i = 0; i < replay.size(); ++i) {
        const float last = batch[(static_cast<size_t>(f.rows - 1) * f.qh * 128) + i];
        if (replay[i] != last) equal = false;
        replay_diff = std::max(replay_diff, std::abs(static_cast<double>(replay[i]) - last));
    }
    std::printf("zha_gpu %s single-row replay: max_abs_vs_last_row=%.8g %s\n", ink ? "inkling2" : "museglimmer",
                replay_diff, equal ? "PASS (bit-identical)" : "FAIL");
    check(equal, "single-row replay equals last batch row");

    // Restore/rebuild: reset tags + recompute all summaries from leaves at positions=n, then replay last row.
    r = f.cache.rebuild(f.n, nullptr);
    check(r.ok(), "rebuild(n) after restore");
    r = f.cache.attend(f.layer, one, 1, nullptr);
    check(r.ok(), "attend after rebuild");
    check_cuda(cudaDeviceSynchronize(), "rebuild attend sync");
    std::vector<float> rebuilt(static_cast<size_t>(f.qh) * 128);
    check_cuda(cudaMemcpy(rebuilt.data(), f.dout, rebuilt.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy rebuilt");
    double rebuild_ref = 0.0, rebuild_diff = 0.0;
    for (int j = 0; j < f.qh; ++j) {
        const double expected = ref::donor_constant_reference(f.n - 1, j / (f.qh / f.heads));
        for (int d = 0; d < 128; ++d) {
            const float got = rebuilt[static_cast<size_t>(j) * 128 + d];
            rebuild_ref = std::max(rebuild_ref, std::abs(static_cast<double>(got) - expected));
            rebuild_diff = std::max(rebuild_diff, std::abs(static_cast<double>(got) - replay[static_cast<size_t>(j) * 128 + d]));
        }
    }
    std::printf("zha_gpu %s rebuild(n)+replay: max_abs_ref=%.8g max_abs_vs_batch=%.8g %s\n",
                ink ? "inkling2" : "museglimmer", rebuild_ref, rebuild_diff,
                (rebuild_ref < 1e-5) ? "PASS" : "FAIL");
    check(rebuild_ref < 1e-5, "rebuild(n) replay matches reference");

    // Caller-side prompt chunking: rebuild(n-rows), run two 64-row attends, compare last row with batch result.
    if (f.rows == 128) {
        r = f.cache.rebuild(f.n - f.rows, nullptr);
        check(r.ok(), "chunked rebuild");
        z::ZhaQuery half = query;
        half.pos = f.dpos;
        r = f.cache.attend(f.layer, half, 64, nullptr);
        check(r.ok(), "chunked attend first 64 rows");
        half.pos = f.dpos + 64;
        r = f.cache.attend(f.layer, half, 64, nullptr);
        check(r.ok(), "chunked attend second 64 rows");
        check_cuda(cudaDeviceSynchronize(), "chunked sync");
        std::vector<float> chunked(static_cast<size_t>(64) * f.qh * 128);
        check_cuda(cudaMemcpy(chunked.data(), f.dout + static_cast<size_t>(64) * f.qh * 128,
                              chunked.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "copy chunked out");
        double chunk_diff = 0.0;
        for (size_t i = 0; i < chunked.size(); ++i) {
            const float b = batch[(static_cast<size_t>(64) * f.qh * 128) + i];
            chunk_diff = std::max(chunk_diff, std::abs(static_cast<double>(chunked[i]) - b));
        }
        std::printf("zha_gpu %s caller chunking 2x64 rows: max_abs_vs_128row=%.8g %s\n",
                    ink ? "inkling2" : "museglimmer", chunk_diff, (chunk_diff < 1e-6) ? "PASS" : "FAIL");
        check(chunk_diff < 1e-6, "two 64-row attend calls equal 128-row batch output");
    }

    f.cleanup();
    return worst;
}

// Random realistic channels/scales with two bound layers (exercises both leaf layouts, binding offsets/stride,
// summaries, recent + far groups, optional rel/sink/gate/bf16 branches). Returns max_abs vs double reference.
double run_random_layout(bool ink) {
    const int heads = ink ? 8 : 2;
    const int qh = ink ? 8 : 4;
    const int layers = 2;
    const int n = 2176;
    const int rows = 8;
    const int pos0 = n - rows;
    const int row = z::row_bytes(ink, heads);
    const int step = z::summary_step(heads);
    z::ZhaConfig cfg;
    cfg.ink = ink;
    cfg.heads = heads;
    cfg.slots = layers;
    cfg.layers = layers;
    cfg.context = n;
    cfg.available = UINT64_MAX;
    z::ZhaCache cache;
    bool local_ok = true;
    Result r = cache.init(cfg);
    check(r.ok(), "random init");
    if (!r.ok()) local_ok = false;

    const size_t arr = static_cast<size_t>(n) * static_cast<size_t>(step);
    uint8_t* pool = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&pool), 2ull * layers * arr), "random summary pool");
    z::ZhaLayer layer[2];
    for (int l = 0; l < layers && local_ok; ++l) {
        r = cache.bind(l, pool + (2ull * l) * arr, pool + (2ull * l + 1) * arr, step, layer[l]);
        check(r.ok(), "random bind layer");
        if (!r.ok()) local_ok = false;
    }
    if (!local_ok) {
        if (pool) cudaFree(pool);
        (void)cache.release();
        return 1e9;
    }

    Rng rng;
    rng.s = ink ? 0xabcdef123456789ull : 0x7777777abcdefull;
    for (int l = 0; l < layers; ++l) {
        uint8_t* hk = host_leaf_ptr(cache, layer[l].k);
        uint8_t* hv = host_leaf_ptr(cache, layer[l].v);
        for (int t = 0; t < n; ++t) {
            fill_random_row(hk + static_cast<size_t>(t) * layer[l].stride, ink, heads, rng);
            fill_random_row(hv + static_cast<size_t>(t) * layer[l].stride, ink, heads, rng);
        }
    }
    check_cuda(cudaDeviceSynchronize(), "random leaves sync");

    // Test the second bound layer (non-zero leaf offsets; interleaved stride for Muse).
    const z::ZhaLayer& lay = layer[1];
    ref::RefRows ref_rows;
    ref_rows.k = host_leaf_ptr(cache, lay.k);
    ref_rows.v = host_leaf_ptr(cache, lay.v);
    ref_rows.stride = lay.stride;
    ref_rows.row = lay.row;
    ref_rows.kv_heads = lay.heads;
    ref_rows.ink = lay.ink;
    check(ref_rows.stride == (ink ? row : 2 * layers * row), "random bound layer stride/layout");

    std::vector<int32_t> positions(rows);
    for (int i = 0; i < rows; ++i) positions[i] = pos0 + i;

    // Random query and optional branch buffers (GPU float layout and matching double copies for the reference).
    ref::RefAttendArgs args;
    args.q_heads = qh;
    args.scale = 1.0 / std::sqrt(128.0);
    const size_t qn = static_cast<size_t>(rows) * qh * 128;
    std::vector<float> qf(qn);
    std::vector<double> qd(qn);
    for (size_t i = 0; i < qn; ++i) {
        qf[i] = static_cast<float>(rng.uniform(-0.5, 0.5));
        qd[i] = qf[i];
    }
    std::vector<float> relf, tablef, sinkf, gatef;
    std::vector<double> reld, tabled, sinkd, gated;
    if (ink) {
        // Inkling-style recent relative bias + sink.
        relf.resize(static_cast<size_t>(rows) * qh * 16);
        reld.resize(relf.size());
        for (size_t i = 0; i < relf.size(); ++i) {
            relf[i] = static_cast<float>(rng.uniform(-0.08, 0.08));
            reld[i] = relf[i];
        }
        tablef.resize(16 * 1024);
        tabled.resize(tablef.size());
        for (size_t i = 0; i < tablef.size(); ++i) {
            tablef[i] = static_cast<float>(rng.uniform(-0.5, 0.5));
            tabled[i] = tablef[i];
        }
        sinkf.resize(static_cast<size_t>(rows) * qh);
        sinkd.resize(sinkf.size());
        for (size_t i = 0; i < sinkf.size(); ++i) {
            sinkf[i] = static_cast<float>(rng.uniform(-1.0, 1.0));
            sinkd[i] = sinkf[i];
        }
    } else {
        // Muse-style output gate + sink.
        gatef.resize(static_cast<size_t>(rows) * qh * 128);
        gated.resize(gatef.size());
        for (size_t i = 0; i < gatef.size(); ++i) {
            gatef[i] = static_cast<float>(rng.uniform(-1.5, 1.5));
            gated[i] = gatef[i];
        }
        args.gate = gated.data();
        args.gate_ld = qh * 128;
        sinkf.resize(static_cast<size_t>(rows) * qh);
        sinkd.resize(sinkf.size());
        for (size_t i = 0; i < sinkf.size(); ++i) {
            sinkf[i] = static_cast<float>(rng.uniform(-1.0, 1.0));
            sinkd[i] = sinkf[i];
        }
    }
    args.q = qd.data();
    if (!reld.empty()) {
        args.rel = reld.data();
        args.table = tabled.data();
    }
    if (!sinkd.empty()) args.sink = sinkd.data();
    std::vector<double> expected(qn);
    ref::attend_batch(ref_rows, positions, args, expected.data());

    // Device buffers.
    int32_t* dpos = nullptr;
    float *dq = nullptr, *drel = nullptr, *dtable = nullptr, *dsink = nullptr, *dgate = nullptr, *dout = nullptr;
    void* dbf16 = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dpos), positions.size() * sizeof(int32_t)), "random pos");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dq), qf.size() * sizeof(float)), "random q");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dout), qf.size() * sizeof(float)), "random out");
    check_cuda(cudaMemcpy(dpos, positions.data(), positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pos copy");
    check_cuda(cudaMemcpy(dq, qf.data(), qf.size() * sizeof(float), cudaMemcpyHostToDevice), "q copy");
    if (!relf.empty()) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&drel), relf.size() * sizeof(float)), "rel alloc");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dtable), tablef.size() * sizeof(float)), "table alloc");
        check_cuda(cudaMemcpy(drel, relf.data(), relf.size() * sizeof(float), cudaMemcpyHostToDevice), "rel copy");
        check_cuda(cudaMemcpy(dtable, tablef.data(), tablef.size() * sizeof(float), cudaMemcpyHostToDevice), "table copy");
    }
    if (!sinkf.empty()) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dsink), sinkf.size() * sizeof(float)), "sink alloc");
        check_cuda(cudaMemcpy(dsink, sinkf.data(), sinkf.size() * sizeof(float), cudaMemcpyHostToDevice), "sink copy");
    }
    if (!gatef.empty()) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dgate), gatef.size() * sizeof(float)), "gate alloc");
        check_cuda(cudaMemcpy(dgate, gatef.data(), gatef.size() * sizeof(float), cudaMemcpyHostToDevice), "gate copy");
    }
    z::ZhaQuery query;
    query.pos = dpos;
    query.q = dq;
    query.heads = qh;
    query.scale = static_cast<float>(args.scale);
    query.out = dout;
    query.rel = drel;
    query.table = dtable;
    query.sink = dsink;
    query.gate = dgate;
    query.ld = gatef.empty() ? 0 : qh * 128;

    // Restore-style rebuild at pos0, then attend the last rows (computes the last completed chunk in-call).
    r = cache.rebuild(pos0, nullptr);
    check(r.ok(), "random rebuild(pos0)");
    r = cache.attend(lay, query, rows, nullptr);
    check(r.ok(), "random attend");
    check_cuda(cudaDeviceSynchronize(), "random attend sync");

    std::vector<float> got(qn);
    check_cuda(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy random out");
    double worst = 0.0;
    for (size_t i = 0; i < qn; ++i) {
        if (!std::isfinite(got[i])) worst = std::numeric_limits<double>::infinity();
        worst = std::max(worst, std::abs(static_cast<double>(got[i]) - expected[i]));
    }
    const double tol = 5e-4;
    const bool pass = worst < tol;
    std::printf("zha_gpu %s random n=%d rows=%d layers=2 heads=%d qheads=%d scan=%s: max_abs=%.8g tol=%.0e %s\n",
                ink ? "inkling2" : "museglimmer", n, rows, heads, qh, ink ? "rel+sink" : "gate+sink", worst, tol,
                pass ? "PASS" : "FAIL");
    check(pass, "random realistic output within tolerance");

    // BF16 output path (Muse gate case): compare bf16-decoded output to the double reference with BF16 slack.
    if (!ink) {
        check_cuda(cudaMalloc(&dbf16, qf.size() * sizeof(uint16_t)), "bf16 alloc");
        z::ZhaQuery bf = query;
        bf.out = nullptr;
        bf.bf16 = dbf16;
        r = cache.attend(lay, bf, rows, nullptr);
        check(r.ok(), "random attend bf16");
        check_cuda(cudaDeviceSynchronize(), "bf16 attend sync");
        std::vector<uint16_t> got_bf16(qf.size());
        check_cuda(cudaMemcpy(got_bf16.data(), dbf16, got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                   "copy bf16 out");
        double bf_worst = 0.0;
        double bf_rel = 0.0;
        bool bf_finite = true;
        for (size_t i = 0; i < qn; ++i) {
            const double decoded = [&]() {
                const uint32_t u = static_cast<uint32_t>(got_bf16[i]) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                return static_cast<double>(f);
            }();
            if (!std::isfinite(decoded)) bf_finite = false;
            const double diff = std::abs(decoded - expected[i]);
            bf_worst = std::max(bf_worst, diff);
            bf_rel = std::max(bf_rel, diff / std::max(1.0, std::abs(expected[i])));
        }
        const bool bf_pass = bf_finite && bf_rel < 0.02;
        std::printf("zha_gpu museglimmer bf16 output: max_abs=%.8g max_rel=%.8g tol_rel=2e-2 %s\n", bf_worst,
                    bf_rel, bf_pass ? "PASS" : "FAIL");
        check(bf_pass, "bf16 output path close to reference (relative bf16 precision)");
        cudaFree(dbf16);
    }

    cudaFree(dpos); cudaFree(dq); cudaFree(dout);
    if (drel) cudaFree(drel);
    if (dtable) cudaFree(dtable);
    if (dsink) cudaFree(dsink);
    if (dgate) cudaFree(dgate);
    cudaFree(pool);
    (void)cache.release();
    return worst;
}

void run_lifecycle_tests() {
    using namespace zha;
    const ZhaOps* ops = z::ops();
    check(ops != nullptr && ops->abi_version == z::kExtensionVersion, "ops table version");
    check(ops != nullptr && ops->caps && ops->init && ops->bind && ops->rebuild && ops->attend && ops->release,
          "ops table function pointers present");
    const ExtensionEntry ink_entry = z::extension_entry(z::kInklingArch);
    const ExtensionEntry muse_entry = z::extension_entry(z::kMuseArch);
    const ExtensionEntry entries[] = {ink_entry, muse_entry};
    check(ink_entry.version == z::kExtensionVersion && ink_entry.abi == ops &&
              std::strcmp(ink_entry.model_arch, "inkling2") == 0,
          "extension_entry builds Inkling model-extension entry");
    check(lookup_extension(entries, "inkling2", z::kExtensionVersion) == ops &&
              lookup_extension(entries, "museglimmer", z::kExtensionVersion) == ops &&
              lookup_extension(entries, "inkling2", z::kExtensionVersion + 1) == nullptr,
          "extension entries resolve through ExtensionEntry lookup by arch/version");
    ZhaCaps caps;
    Result r = ops->caps(-1, &caps);
    check(r.ok(), "ops caps query");
    check(caps.has(ZhaCap::Available) && caps.has(ZhaCap::MappedHostSupported) && caps.has(ZhaCap::Portable),
          "runtime caps report mapped host/UVA/Portable available on GPU");
    check(!z::base_caps().has(ZhaCap::Portable) && !z::base_caps().has(ZhaCap::Available),
          "static base caps never claim runtime Portable/Available");
    check(caps.has(ZhaCap::OptIn) && caps.has(ZhaCap::Lossy) && caps.has(ZhaCap::SingleGpu) &&
              caps.has(ZhaCap::SingleSession) && caps.has(ZhaCap::RequiresSpecZero) && caps.max_rows == z::kMaxRows,
          "runtime caps keep restriction flags");

    // Invalid config returns explicit Result (no exception, no device allocation).
    z::ZhaCache bad;
    z::ZhaConfig cfg;
    cfg.ink = true;
    cfg.heads = 2;
    cfg.slots = 1;
    cfg.layers = 1;
    cfg.context = 1024;
    cfg.available = UINT64_MAX;
    cfg.context = 1000;
    r = bad.init(cfg);
    check(!r.ok() && contains(r.message, "1024..1048576"), "init context <1024 rejected explicitly");
    cfg.context = 1024;
    cfg.heads = 9;
    r = bad.init(cfg);
    check(!r.ok() && contains(r.message, "1..8"), "init heads >8 rejected explicitly");
    cfg.heads = 2;
    cfg.available = 1;
    r = bad.init(cfg);
    check(!r.ok() && contains(r.message, "pinned RAM"), "init budget refusal");
    check(!bad.initialized(), "failed init leaves cache uninitialized");

    // Valid tiny cache through the extension table; zero leaves -> zero output at position 0.
    z::ZhaCache cache;
    cfg.available = UINT64_MAX;
    cfg.ink = false;
    cfg.heads = 2;
    cfg.slots = 2;
    cfg.layers = 1;
    cfg.context = 1024;
    r = ops->init(&cache, cfg);
    check(r.ok() && cache.initialized() && cache.bound() == 0 && cache.leaf_bytes() == z::leaf_bytes(false, 2, 1, 1024),
          "ops init valid tiny cache");
    if (r.ok()) {
        std::memset(cache.leaf_host(), 0, static_cast<size_t>(cache.leaf_bytes()));
        check_cuda(cudaDeviceSynchronize(), "zero leaves sync");
        const int step = z::summary_step(2);
        const size_t arr = static_cast<size_t>(1024) * step;
        uint8_t* pool = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&pool), 2 * arr), "tiny summary pool");
        z::ZhaLayer layer;
        r = ops->bind(&cache, 0, pool, pool + arr, step, &layer);
        check(r.ok(), "ops bind");
        z::ZhaLayer dup;
        r = ops->bind(&cache, 0, pool, pool + arr, step, &dup);
        check(!r.ok() && contains(r.message, "duplicate"), "duplicate bind refused");
        r = ops->bind(&cache, 1, pool, pool + arr, step, &dup);
        check(!r.ok() && contains(r.message, "all"), "bind beyond configured layers refused");
        r = ops->bind(&cache, -1, pool, pool + arr, step, &dup);
        check(!r.ok(), "bind negative slot refused");
        r = ops->bind(&cache, 0, pool, pool + arr, step + 16, &dup);
        check(!r.ok() && contains(r.message, "summary_step"), "bind mismatched summary_step refused");

        int32_t* dpos = nullptr;
        float *dq = nullptr, *dout = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dpos), sizeof(int32_t)), "tiny pos alloc");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dq), 128 * sizeof(float)), "tiny q alloc");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dout), 128 * sizeof(float)), "tiny out alloc");
        const int32_t zero_pos = 0;
        const float zero_q[128] = {};
        check_cuda(cudaMemcpy(dpos, &zero_pos, sizeof(int32_t), cudaMemcpyHostToDevice), "tiny pos copy");
        check_cuda(cudaMemcpy(dq, zero_q, sizeof(zero_q), cudaMemcpyHostToDevice), "tiny q copy");
        z::ZhaQuery query;
        query.pos = dpos;
        query.q = dq;
        query.heads = 2;
        query.scale = 1.0f;
        query.out = dout;
        r = ops->attend(layer, query, 1, nullptr);
        check(r.ok(), "ops attend rows=1");
        check_cuda(cudaDeviceSynchronize(), "ops attend sync");
        float out[128] = {};
        check_cuda(cudaMemcpy(out, dout, sizeof(out), cudaMemcpyDeviceToHost), "tiny out copy");
        bool zero = true;
        for (float v : out) {
            if (!std::isfinite(v) || v != 0.0f) zero = false;
        }
        check(zero, "zero leaves produce zero output");
        r = ops->attend(layer, query, 0, nullptr);
        check(!r.ok() && contains(r.message, "8192"), "attend rows=0 explicit refusal");
        r = ops->attend(layer, query, z::kMaxRows + 1, nullptr);
        check(!r.ok() && contains(r.message, "8192"), "attend rows>8192 explicit refusal (no throw)");
        r = ops->rebuild(&cache, -1, nullptr);
        check(!r.ok() && contains(r.message, "0..context"), "rebuild negative refused");
        r = ops->rebuild(&cache, 1025, nullptr);
        check(!r.ok(), "rebuild >context refused");
        r = ops->release(&cache);
        check(r.ok() && !cache.initialized(), "ops release");
        r = ops->init(&cache, cfg);
        check(r.ok(), "re-init after release");
        if (r.ok()) (void)ops->release(&cache);
        cudaFree(dpos); cudaFree(dq); cudaFree(dout);
        cudaFree(pool);
    }
}

void run_safety_tests() {
    using namespace zha;
    const ZhaOps* ops = z::ops();
    z::ZhaConfig cfg;
    cfg.ink = true;
    cfg.heads = 8;
    cfg.slots = 2;
    cfg.layers = 2;
    cfg.context = 1024;
    cfg.available = UINT64_MAX;

    z::ZhaCache cache;
    Result r = ops->init(&cache, cfg);
    check(r.ok(), "safety init");
    if (!r.ok()) return;
    std::memset(cache.leaf_host(), 0, static_cast<size_t>(cache.leaf_bytes()));
    check_cuda(cudaDeviceSynchronize(), "safety leaves sync");
    const int step = z::summary_step(8);
    const size_t arr = static_cast<size_t>(1024) * step;
    uint8_t* pool = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&pool), 4ull * arr), "safety summary pool");
    z::ZhaLayer layer0, layer1;
    r = ops->bind(&cache, 0, pool, pool + arr, step, &layer0);
    check(r.ok(), "safety bind layer0");
    r = ops->bind(&cache, 1, pool + 2 * arr, pool + 3 * arr, step, &layer1);
    check(r.ok(), "safety bind layer1");
    check(layer0.owner_generation != 0 && layer0.owner_generation == layer1.owner_generation,
          "bind populates owner_generation");

    ZhaCaps caps;
    r = ops->caps(-1, &caps);
    check(r.ok() && caps.has(ZhaCap::Portable) && caps.has(ZhaCap::Available) &&
              caps.has(ZhaCap::MappedHostSupported),
          "runtime caps report Portable with mapped host/UVA");
    ZhaCaps bad_caps;
    r = ops->caps(9999, &bad_caps);
    check(!r.ok(), "caps probe on invalid device refuses without claiming Portable");
    const ZhaCaps cache_caps = cache.capabilities();
    check(cache_caps.has(ZhaCap::Portable) && cache_caps.has(ZhaCap::Available),
          "active cache capabilities include runtime Portable/Available");

    int32_t* dpos = nullptr;
    float *dq = nullptr, *dout = nullptr;
    const int qheads = 8;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dpos), 4 * sizeof(int32_t)), "safety pos alloc");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dq), qheads * 128 * sizeof(float)), "safety q alloc");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dout), qheads * 128 * sizeof(float)), "safety out alloc");
    std::vector<float> zero_q(static_cast<size_t>(qheads) * 128, 0.0f);
    check_cuda(cudaMemcpy(dq, zero_q.data(), zero_q.size() * sizeof(float), cudaMemcpyHostToDevice), "safety q copy");
    int32_t pos0 = 0;
    check_cuda(cudaMemcpy(dpos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice), "safety pos copy");
    z::ZhaQuery query;
    query.pos = dpos;
    query.q = dq;
    query.heads = qheads;
    query.scale = 1.0f;
    query.out = dout;

    // Ownership / modified-layer validation.
    {
        z::ZhaLayer modified = layer0;
        modified.ks = layer0.ks + 16;
        r = cache.attend(modified, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "does not match"), "cache.attend refuses modified layer record");
        r = ops->attend(modified, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "does not match"), "ops.attend refuses modified layer record");
        z::ZhaLayer unowned = layer0;
        unowned.owner_generation = 0;
        r = cache.attend(unowned, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "not bound"), "cache.attend refuses unowned layer generation");
        r = ops->attend(unowned, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "active") && contains(r.message, "stale"),
              "ops.attend refuses unowned layer generation");
        z::ZhaLayer foreign = layer0;
        foreign.owner_generation = layer0.owner_generation + 777;
        r = cache.attend(foreign, query, 1, nullptr);
        check(!r.ok(), "cache.attend refuses foreign layer generation");
        r = ops->attend(foreign, query, 1, nullptr);
        check(!r.ok(), "ops.attend refuses foreign layer generation");
    }

    // Device position bounds/contiguity validation before kernels.
    {
        auto set_pos = [&](const std::vector<int32_t>& values) {
            check_cuda(cudaMemcpy(dpos, values.data(), values.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                       "safety set pos");
        };
        set_pos({-1});
        r = cache.attend(layer0, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "out of range"), "negative device position refused before launch");
        set_pos({1024});
        r = cache.attend(layer0, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "out of range"), "position >= context refused before launch");
        set_pos({10, 11, 13});
        r = cache.attend(layer0, query, 3, nullptr);
        check(!r.ok() && contains(r.message, "consecutive"), "non-contiguous device positions refused");
        set_pos({1023, 1024});
        r = cache.attend(layer0, query, 2, nullptr);
        check(!r.ok() && contains(r.message, "out of range"), "row run crossing context refused");
        set_pos({0, 1, 2, 3});
        r = ops->attend(layer0, query, 4, nullptr);
        if (!r.ok()) std::fprintf(stderr, "valid contiguous attend error: %s\n", r.message.c_str());
        check(r.ok(), "valid contiguous device positions accepted");
        check_cuda(cudaDeviceSynchronize(), "safety valid attend sync");
    }

    // Stale layer after release and reuse of the generation.
    {
        r = cache.release();
        check(r.ok() && !cache.initialized(), "safety release");
        check(!cache.capabilities().has(ZhaCap::Portable), "released cache does not claim Portable");
        r = ops->attend(layer0, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "active"), "ops.attend refuses stale layer after release");
        r = cache.attend(layer0, query, 1, nullptr);
        check(!r.ok() && contains(r.message, "released"), "cache.attend refuses after release");
        r = cache.rebuild(0, nullptr);
        check(!r.ok() && contains(r.message, "released"), "cache.rebuild refuses after release");
        z::ZhaLayer tmp;
        r = cache.bind(1, pool, pool + arr, step, tmp);
        check(!r.ok() && contains(r.message, "released"), "cache.bind refuses after release");
        r = ops->init(&cache, cfg);
        check(r.ok(), "safety re-init after release");
        if (r.ok()) {
            std::memset(cache.leaf_host(), 0, static_cast<size_t>(cache.leaf_bytes()));
            check_cuda(cudaDeviceSynchronize(), "safety reinit leaves sync");
            r = ops->attend(layer0, query, 1, nullptr);
            check(!r.ok() && contains(r.message, "active"), "old layer refused after cache re-init");
            z::ZhaLayer new_layer;
            r = cache.bind(0, pool, pool + arr, step, new_layer);
            check(r.ok(), "bind new layer after re-init");
            r = cache.attend(layer0, query, 1, nullptr);
            check(!r.ok() && contains(r.message, "not bound"), "old generation layer refused by re-inited cache");
            r = cache.attend(new_layer, query, 1, nullptr);
            check(r.ok(), "new generation layer accepted");
            check_cuda(cudaDeviceSynchronize(), "safety new generation attend sync");
            r = cache.release();
            check(r.ok(), "safety second release");
        }
    }

    // Single-stream restriction and release while a kernel is in flight (release must synchronize before free).
    {
        z::ZhaCache stream_cache;
        r = ops->init(&stream_cache, cfg);
        check(r.ok(), "stream cache init");
        if (r.ok()) {
            std::memset(stream_cache.leaf_host(), 0, static_cast<size_t>(stream_cache.leaf_bytes()));
            check_cuda(cudaDeviceSynchronize(), "stream cache leaves sync");
            z::ZhaLayer slayer;
            r = stream_cache.bind(0, pool, pool + arr, step, slayer);
            check(r.ok(), "stream cache bind");
            cudaStream_t s1 = nullptr, s2 = nullptr;
            check_cuda(cudaStreamCreate(&s1), "create stream 1");
            check_cuda(cudaStreamCreate(&s2), "create stream 2");
            r = stream_cache.attend(slayer, query, 4, s1);
            check(r.ok(), "first stream attend accepted");
            r = stream_cache.attend(slayer, query, 4, s2);
            check(!r.ok() && contains(r.message, "single-stream"), "second stream attend refused");
            r = stream_cache.rebuild(0, s2);
            check(!r.ok() && contains(r.message, "single-stream"), "second stream rebuild refused");
            r = stream_cache.attend(slayer, query, 4, s1);
            check(r.ok(), "same stream attend accepted");
            // No stream/device sync before release: release must synchronize the allocation device itself.
            r = stream_cache.release();
            check(r.ok(), "release synchronizes in-flight kernels before free");
            check(cudaGetLastError() == cudaSuccess, "no CUDA error after in-flight release");
            if (!stream_cache.initialized()) {
                r = ops->attend(slayer, query, 4, s1);
                check(!r.ok(), "stream layer stale after release");
            }
            cudaStreamDestroy(s1);
            cudaStreamDestroy(s2);
        }
    }

    // Multi-GPU device mismatch checks when two CUDA devices are visible.
    {
        int count = 0;
        cudaGetDeviceCount(&count);
        if (count >= 2) {
            int original = 0;
            cudaGetDevice(&original);
            const int d0 = 0, d1 = 1;
            check_cuda(cudaSetDevice(d0), "set device 0 for mismatch test");
            z::ZhaCache dev_cache;
            r = ops->init(&dev_cache, cfg);
            check(r.ok(), "device cache init on device 0");
            if (r.ok()) {
                std::memset(dev_cache.leaf_host(), 0, static_cast<size_t>(dev_cache.leaf_bytes()));
                check_cuda(cudaDeviceSynchronize(), "device cache leaves sync");
                z::ZhaLayer d_layer0, d_layer1;
                r = dev_cache.bind(0, pool, pool + arr, step, d_layer0);
                check(r.ok(), "device cache bind layer0 on device 0");
                r = dev_cache.rebuild(0, nullptr);
                check(r.ok(), "device cache rebuild on device 0");
                check_cuda(cudaSetDevice(d1), "switch to device 1");
                r = dev_cache.bind(1, pool + 2 * arr, pool + 3 * arr, step, d_layer1);
                check(!r.ok() && contains(r.message, "active CUDA device"),
                      "bind on wrong active device refused with explicit error");
                r = dev_cache.rebuild(0, nullptr);
                check(!r.ok() && contains(r.message, "active CUDA device"),
                      "rebuild on wrong active device refused");
                r = dev_cache.attend(d_layer0, query, 1, nullptr);
                check(!r.ok() && contains(r.message, "active CUDA device"),
                      "attend on wrong active device refused");
                r = dev_cache.release();
                check(r.ok(), "release from another active device switches device to sync/free");
                int after = -1;
                cudaGetDevice(&after);
                check(after == d1, "release restores caller active device");
                check_cuda(cudaSetDevice(original), "restore original CUDA device");
            } else {
                check_cuda(cudaSetDevice(original), "restore original CUDA device after failure");
            }
        } else {
            std::printf("zha_gpu device-mismatch check skipped (only %d visible CUDA device)\n", count);
        }
    }

    cudaFree(dpos);
    cudaFree(dq);
    cudaFree(dout);
    cudaFree(pool);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) {
        std::printf("zha_gpu_test: no CUDA device, skipping\n");
        return 77;
    }
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        std::printf("zha_gpu_test: device %d %s sm_%d%d\n", device, prop.name, prop.major, prop.minor);
    }
    fails = 0;

    run_constant_layout(false);  // Muse layout
    run_constant_layout(true);   // Inkling layout
    run_random_layout(false);
    run_random_layout(true);
    run_lifecycle_tests();
    run_safety_tests();

    if (fails == 0) {
        std::printf("zha_gpu_test: PASS\n");
        return 0;
    }
    std::printf("zha_gpu_test: FAIL (%d)\n", fails);
    return 1;
}
