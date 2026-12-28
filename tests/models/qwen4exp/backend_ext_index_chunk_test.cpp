// tests/models/qwen4exp/backend_ext_index_chunk_test.cpp - a chunk's index appends side by side against the appends in order.
//
// qsa_index_append with first_cell set pools a chunk's blocks in parallel.  Tail, dead key, pooled blocks and block
// position must be the bits the appends in order leave, for chunks that start at cell 0, inside a block, at a block's
// first and last cell, that end inside a block, and for one chunk after another.  Exit 77 without a CUDA device.
#include "basalt/backend/cuda/probe.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace ext = basalt::models::qwen4exp::backend_ext;
namespace backend = basalt::backend;

constexpr int64_t kDim = 128, kBlock = 4, kRot = 64, kCells = 6000, kStride = 160;
constexpr int64_t kBlocks = kCells / kBlock + 2;

struct State {
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    ext::QsaIndexerBuffers buffers() const { return {tail, dead, pooled, kStride, block_pos, kCells}; }
    void make() {
        cudaMalloc(&tail, kBlock * kDim * 4);
        cudaMalloc(&dead, kDim * 4);
        cudaMalloc(&pooled, kBlocks * kStride * 4);
        cudaMalloc(&block_pos, 4);
        cudaMemset(tail, 0, kBlock * kDim * 4);
        cudaMemset(dead, 0, kDim * 4);
        cudaMemset(pooled, 0, kBlocks * kStride * 4);
        cudaMemset(block_pos, 0, 4);
    }
    std::vector<uint8_t> bytes() const {
        std::vector<uint8_t> b((kBlock * kDim + kDim + kBlocks * kStride + 1) * 4);
        uint8_t* p = b.data();
        cudaMemcpy(p, tail, kBlock * kDim * 4, cudaMemcpyDeviceToHost);
        p += kBlock * kDim * 4;
        cudaMemcpy(p, dead, kDim * 4, cudaMemcpyDeviceToHost);
        p += kDim * 4;
        cudaMemcpy(p, pooled, kBlocks * kStride * 4, cudaMemcpyDeviceToHost);
        p += kBlocks * kStride * 4;
        cudaMemcpy(p, block_pos, 4, cudaMemcpyDeviceToHost);
        return b;
    }
};

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::unique_ptr<backend::Device> device;
    std::string why;
    if (!backend::cuda::open_cuda_device(0, device, &why).ok()) {
        std::printf("FAIL: open device: %s\n", why.c_str());
        return 1;
    }
    const ext::Ops* ops = ext::extension_ops();
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    uint32_t rng = 77u;
    const auto next = [&] {
        rng = rng * 1664525u + 1013904223u;
        return ((rng >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
    };
    const int64_t half = kRot / 2;
    std::vector<float> raw(kCells * kDim), gamma(kDim), cs(kCells * half), sn(kCells * half);
    std::vector<int32_t> pos(kCells);
    for (float& v : raw) v = next() * 3.0f;
    for (float& v : gamma) v = 0.5f + std::fabs(next());
    for (int64_t i = 0; i < kCells * half; ++i) {
        const float angle = next() * 3.0f;
        cs[i] = std::cos(angle);
        sn[i] = std::sin(angle);
    }
    for (int64_t i = 0; i < kCells; ++i) pos[i] = static_cast<int32_t>(i);
    float *d_raw = nullptr, *d_gamma = nullptr, *d_cs = nullptr, *d_sn = nullptr;
    int32_t* d_pos = nullptr;
    cudaMalloc(&d_raw, raw.size() * 4);
    cudaMalloc(&d_gamma, gamma.size() * 4);
    cudaMalloc(&d_cs, cs.size() * 4);
    cudaMalloc(&d_sn, sn.size() * 4);
    cudaMalloc(&d_pos, pos.size() * 4);
    cudaMemcpy(d_raw, raw.data(), raw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sn, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);

    ext::QsaIndexPlan plan;
    plan.shape.idx_dim = kDim;
    plan.shape.idx_block = kBlock;
    plan.shape.n_rot = kRot;
    plan.idx_k_norm = d_gamma;
    plan.eps = 1e-6f;
    State in_order, side_by_side;
    in_order.make();
    side_by_side.make();
    const auto append = [&](const State& st, int64_t cell, int rows, bool chunk) {
        ext::QsaIndexArgs a;
        a.raw_k = d_raw + cell * kDim;
        a.pos_dev = d_pos + cell;
        a.cos_tab = d_cs;
        a.sin_tab = d_sn;
        a.buffers = st.buffers();
        a.rows = rows;
        a.first_cell = chunk ? cell : -1;
        a.stream = backend::Stream::from_native(stream);
        const backend::Result r = ops->qsa_index_append(*device, plan, a);
        if (!r.ok()) std::printf("FAIL: qsa_index_append: %s\n", r.message.c_str());
        return r.ok();
    };
    // chunks one after another: from cell 0, ending inside a block, starting at each place of a block (280: the third), one of
    // a single block, the last one ending at the sequence's last cell
    const int chunks[] = {2049, 2, 5, 1, 511, 4, 8, 3, 1030, 6, 2048, 37, 6, 280, 10};
    static_assert(2049 + 2 + 5 + 1 + 511 + 4 + 8 + 3 + 1030 + 6 + 2048 + 37 + 6 + 280 + 10 == kCells, "the chunks fill the sequence");
    int failures = 0;
    int64_t cell = 0;
    for (const int rows : chunks) {
        if (!append(in_order, cell, rows, false) || !append(side_by_side, cell, rows, true)) return 1;
        cudaStreamSynchronize(stream);
        const bool same = in_order.bytes() == side_by_side.bytes();
        std::printf("%s: %d rows from cell %lld\n", same ? "ok" : "FAIL", rows, static_cast<long long>(cell));
        failures += !same;
        cell += rows;
    }
    if (failures) {
        std::printf("backend_ext_index_chunk_test: %d failures\n", failures);
        return 1;
    }
    std::printf("backend_ext_index_chunk_test: ok\n");
    return 0;
}
