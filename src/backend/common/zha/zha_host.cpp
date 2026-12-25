// src/backend/common/zha/zha_host.cpp - host-only ZHA layout/capability validation (no CUDA headers).
//
// Fork-owned implementation of the validation helpers declared in include/basalt/backend/stages/zha.hpp.
// Kept CUDA-free so tests/backend/run_host_tests.sh can compile and run the host ZHA test without a GPU.

#include "basalt/backend/stages/zha.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace basalt::backend::zha {
namespace {

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return true;
    out = a * b;
    return false;
}

}  // namespace

Result validate_config(const ZhaConfig& cfg) {
    if (cfg.context < kMinContext || cfg.context > kMaxContext) {
        return error("ZHA requires 1024..1048576 positions (got " + std::to_string(cfg.context) + ")");
    }
    if (cfg.heads <= 0 || cfg.heads > kMaxHeads) {
        return error("ZHA requires 1..8 KV heads (got " + std::to_string(cfg.heads) + ")");
    }
    if (cfg.layers <= 0) return error("ZHA requires at least one global layer");
    if (cfg.slots < cfg.layers) {
        return error("ZHA slots must be >= layers (slots=" + std::to_string(cfg.slots) +
                     ", layers=" + std::to_string(cfg.layers) + ")");
    }
    uint64_t row = static_cast<uint64_t>(row_bytes(cfg.ink, cfg.heads));
    uint64_t bytes = 0;
    uint64_t tmp = 0;
    if (mul_overflow_u64(row, static_cast<uint64_t>(cfg.layers), tmp) ||
        mul_overflow_u64(tmp, static_cast<uint64_t>(cfg.context), bytes) ||
        mul_overflow_u64(bytes, 2ull, bytes)) {
        return error("ZHA leaf size overflows 64-bit arithmetic");
    }
    // Also check the scratch formula for overflow (row is bounded, but layers is caller-controlled).
    uint64_t per_layer = 0;
    uint64_t scratch = 0;
    if (mul_overflow_u64(static_cast<uint64_t>(kRing), 2ull * row + sizeof(int32_t), per_layer) ||
        mul_overflow_u64(per_layer, static_cast<uint64_t>(cfg.layers), tmp) ||
        mul_overflow_u64(2ull * static_cast<uint64_t>(kMaxRows + kRing), row, scratch) ||
        scratch > std::numeric_limits<uint64_t>::max() - tmp) {
        return error("ZHA scratch size overflows 64-bit arithmetic");
    }
    if (bytes > cfg.available) {
        return error("ZHA needs " + std::to_string(bytes >> 20) + " MiB of pinned RAM and its GPU staging buffers (" +
                     std::to_string(bytes) + " leaf bytes > available " + std::to_string(cfg.available) + ")");
    }
    return {};
}

Result validate_rows(int rows) {
    if (rows <= 0 || rows > kMaxRows) {
        return error("invalid ZHA row count: rows must be in 1.." + std::to_string(kMaxRows) +
                     " (split prompts/prefill chunks with more than 8192 rows into sequential attend calls)");
    }
    return {};
}

Result validate_bind(int heads, const void* ks, const void* vs, int summary_step_bytes) {
    if (heads <= 0 || heads > kMaxHeads) {
        return error("ZHA bind: invalid KV head count " + std::to_string(heads));
    }
    if (ks == nullptr || vs == nullptr) return error("ZHA bind: ks/vs summary pointers must be non-null");
    if (ks == vs) return error("ZHA bind: ks and vs must be distinct summary arrays");
    const int expected = summary_step(heads);
    if (summary_step_bytes != expected) {
        return error("ZHA bind: summary_step must equal summary_step(heads)=" + std::to_string(expected) +
                     " bytes (got " + std::to_string(summary_step_bytes) +
                     "); allocate each layer's ks/vs arrays as summary_array_bytes(heads, context)");
    }
    return {};
}

Result validate_rebuild(int64_t positions, int64_t context) {
    if (positions < 0 || positions > context) {
        return error("ZHA rebuild positions must be in 0..context (positions=" + std::to_string(positions) +
                     ", context=" + std::to_string(context) + ")");
    }
    return {};
}

Result validate_positions(const int32_t* positions, int rows, int64_t context) {
    Result r = validate_rows(rows);
    if (!r.ok()) return r;
    if (positions == nullptr) return error("ZHA query: positions pointer is null");
    if (context < kMinContext || context > kMaxContext) {
        return error("ZHA positions: invalid cache context " + std::to_string(context));
    }
    const int64_t base = static_cast<int64_t>(positions[0]);
    for (int i = 0; i < rows; ++i) {
        const int64_t pos = static_cast<int64_t>(positions[i]);
        if (pos < 0 || pos >= context) {
            return error("ZHA query: position out of range at row " + std::to_string(i) + " (pos=" +
                         std::to_string(pos) + ", valid 0.." + std::to_string(context - 1) + ")");
        }
        const int64_t expected = base + static_cast<int64_t>(i);
        if (pos != expected) {
            return error("ZHA query: positions must be consecutive pos[r] == pos[0] + r (row " +
                         std::to_string(i) + " has " + std::to_string(pos) + ", expected " +
                         std::to_string(expected) + ")");
        }
    }
    if (base + static_cast<int64_t>(rows) > context) {
        return error("ZHA query: consecutive rows extend past context (pos[0]=" + std::to_string(base) +
                     ", rows=" + std::to_string(rows) + ", context=" + std::to_string(context) + ")");
    }
    return {};
}

Result validate_query(const ZhaLayer& layer, const ZhaQuery& query, int rows) {
    Result r = validate_rows(rows);
    if (!r.ok()) return r;
    if (layer.heads <= 0 || layer.heads > kMaxHeads) {
        return error("ZHA layer: KV heads must be in 1..8 (got " + std::to_string(layer.heads) + ")");
    }
    const int expected_row = row_bytes(layer.ink, layer.heads);
    if (layer.row != expected_row) {
        return error("ZHA layer: row must be " + std::to_string(expected_row) + " for the " +
                     (layer.ink ? "head by head" : "all heads") + " layout (got " + std::to_string(layer.row) + ")");
    }
    if (layer.stride <= 0) return error("ZHA layer: stride must be positive");
    if (layer.ink) {
        if (layer.stride != layer.row) {
            return error("ZHA layer: a head-by-head leaf stride must equal row (" + std::to_string(layer.row) +
                         "), got " + std::to_string(layer.stride));
        }
    } else {
        if (layer.stride < 2 * layer.row || layer.stride % (2 * layer.row) != 0) {
            return error("ZHA layer: Muse leaf stride must be 2*layers*row, got " + std::to_string(layer.stride));
        }
    }
    if (layer.summary_stride != summary_step(layer.heads) * kChunk) {
        return error("ZHA layer: summary_stride must equal summary_step(heads)*64 = " +
                     std::to_string(summary_step(layer.heads) * kChunk) + " (got " +
                     std::to_string(layer.summary_stride) + ")");
    }
    if (layer.k == nullptr || layer.v == nullptr || layer.ks == nullptr || layer.vs == nullptr ||
        layer.stage == nullptr || layer.tail == nullptr || layer.tags == nullptr) {
        return error("ZHA layer: unbound layer or null leaf/summary/stage/tail/tag pointer");
    }
    if (query.pos == nullptr || query.q == nullptr) return error("ZHA query: pos and q pointers are required");
    if (query.heads <= 0 || query.heads > 65535) {
        return error("ZHA query: heads must be in 1..65535 (got " + std::to_string(query.heads) + ")");
    }
    if (query.heads % layer.heads != 0) {
        return error("ZHA query: query heads (" + std::to_string(query.heads) +
                     ") must be a multiple of KV heads (" + std::to_string(layer.heads) + ")");
    }
    if (!std::isfinite(query.scale)) return error("ZHA query: scale must be finite");
    if (query.out == nullptr && query.bf16 == nullptr) {
        return error("ZHA query: out (FP32) or bf16 output pointer is required");
    }
    if (query.rel != nullptr && query.table == nullptr) {
        return error("ZHA query: rel requires table [16][1024]");
    }
    if (query.gate != nullptr) {
        const int64_t min_ld = static_cast<int64_t>(query.heads) * kHeadDim;
        if (query.ld < min_ld) {
            return error("ZHA query: gate ld must be >= heads*128 (" + std::to_string(min_ld) + "), got " +
                         std::to_string(query.ld));
        }
    }
    return {};
}

}  // namespace basalt::backend::zha
