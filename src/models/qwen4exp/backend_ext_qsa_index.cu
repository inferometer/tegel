// src/models/qwen4exp/backend_ext_qsa_index.cu - the pooled keys that the choice of cells reads, of the Qwen4 old-GPU
// QSA extension ops (qsa_index_append).  Plain sm_60+ compatible CUDA.  Exact semantics and layouts are documented in
// include/basalt/models/qwen4exp/backend_ext.hpp.
#include "basalt/core/device.hpp"
#include "models/qwen4exp/backend_ext_qsa.cuh"

namespace basalt::models::qwen4exp::backend_ext {
namespace {

struct QsaIndexKernelArgs {
    const float* raw_k;
    const int32_t* pos_dev;
    int32_t pos_base;
    const float* gamma;
    float eps;
    float* tail;
    float* dead;
    float* pooled;
    int64_t pooled_stride;
    int32_t* block_pos;
    const float* cos_tab;
    const float* sin_tab;
    int64_t rows;
    int64_t idx_dim;
    int64_t idx_block;
    int64_t n_rot;
    int64_t max_cells;
};

__global__ void qsa_index_append_kernel(QsaIndexKernelArgs a) {
    __shared__ float red[8];
    const int64_t D = a.idx_dim;
    const int64_t R = a.idx_block;
    const int64_t half = a.n_rot / 2;
    const float inv_r = 1.0f / static_cast<float>(R);
    const int tid = threadIdx.x;

    for (int64_t row = 0; row < a.rows; ++row) {
        const int64_t cell = a.pos_dev != nullptr ? static_cast<int64_t>(a.pos_dev[row]) : row;
        if (cell < 0 || cell >= a.max_cells) continue;
        const int64_t slot = cell % R;
        const bool first = (cell == 0);
        const bool complete = (slot == R - 1);

        if (slot < R - 1) {
            for (int64_t d = tid; d < D; d += blockDim.x) {
                const float raw = a.raw_k[row * D + d];
                a.tail[slot * D + d] = fp16_bits_to_f32(f32_to_fp16(raw));
            }
        }
        if (!first && !complete) {
            __syncthreads();
            continue;
        }

        auto incoming_at = [&](int64_t d) -> float {
            const float raw = a.raw_k[row * D + d];
            return fp16_bits_to_f32(f32_to_fp16(raw));
        };
        auto mean_at = [&](int64_t d) -> float {
            if (first) {
                const float incoming = incoming_at(d);
                float sum = incoming;
                for (int64_t j = 1; j < R; ++j) sum += incoming;
                return sum * inv_r;
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < R - 1; ++j) sum += a.tail[j * D + d];
            sum += incoming_at(d);
            return sum * inv_r;
        };

        float part = 0.0f;
        for (int64_t d = tid; d < D; d += blockDim.x) {
            const float m = mean_at(d);
            part += m * m;
        }
        const float ss = block_sum_256_qsa(part, red);
        const float scale = rsqrt_f32(ss / static_cast<float>(D) + a.eps);

        const int64_t block = complete ? cell / R : 0;
        const int64_t rot_pos = complete ? static_cast<int64_t>(a.pos_base) + block * R : 0;
        float* dst = first ? a.pooled : a.pooled + block * a.pooled_stride;

        for (int64_t d = tid; d < D; d += blockDim.x) {
            if (d < a.n_rot) continue;
            const float y = (scale * mean_at(d)) * a.gamma[d];
            dst[d] = y;
            if (first) a.dead[d] = y;
        }
        for (int64_t i = tid; i < half; i += blockDim.x) {
            const float av = (scale * mean_at(i)) * a.gamma[i];
            const float bv = (scale * mean_at(i + half)) * a.gamma[i + half];
            const float c = a.cos_tab[rot_pos * half + i];
            const float s = a.sin_tab[rot_pos * half + i];
            float oa = 0.0f, ob = 0.0f;
            rope_neox_pair(av, bv, c, s, oa, ob);
            dst[i] = oa;
            dst[i + half] = ob;
            if (first) {
                a.dead[i] = oa;
                a.dead[i + half] = ob;
            }
        }
        if (!first) {
            float* spare = a.pooled + (block + 1) * a.pooled_stride;
            for (int64_t d = tid; d < D; d += blockDim.x) spare[d] = a.dead[d];
            if (tid == 0) a.block_pos[0] = static_cast<int32_t>(rot_pos);
        }
        __syncthreads();
    }
}

// The appends of a chunk whose rows are the cells a.first_cell, a.first_cell + 1, ...: one block of threads pools one
// block of cells that ends inside the chunk, with the sums in the order of qsa_index_append_kernel, so the bits are
// its bits.  After Basalt's native_qsa_indexer_append_batch (src/models/qwen4exp/kernels/native_qsa_indexer.cu,
// Basalt-Ampere 4aaccf2ab, MIT, see THIRD_PARTY_LICENSES): the idea of a chunk's appends in three launches; written
// new for this kernel's state.
__global__ void qsa_index_pool_blocks_kernel(QsaIndexKernelArgs a, int64_t first_cell) {
    __shared__ float red[8];
    const int64_t D = a.idx_dim;
    const int64_t R = a.idx_block;
    const int64_t half = a.n_rot / 2;
    const float inv_r = 1.0f / static_cast<float>(R);
    const int tid = threadIdx.x;
    const int64_t block = first_cell / R + blockIdx.x;
    // a cell before the chunk is in the tail, where its append left it
    auto mean_at = [&](int64_t d) -> float {
        float sum = 0.0f;
        for (int64_t j = 0; j < R; ++j) {
            const int64_t row = block * R + j - first_cell;
            sum += row < 0 ? a.tail[j * D + d] : fp16_bits_to_f32(f32_to_fp16(a.raw_k[row * D + d]));
        }
        return sum * inv_r;
    };
    float part = 0.0f;
    for (int64_t d = tid; d < D; d += blockDim.x) {
        const float m = mean_at(d);
        part += m * m;
    }
    const float ss = block_sum_256_qsa(part, red);
    const float scale = rsqrt_f32(ss / static_cast<float>(D) + a.eps);
    const int64_t rot_pos = static_cast<int64_t>(a.pos_base) + block * R;
    float* dst = a.pooled + block * a.pooled_stride;
    for (int64_t d = tid; d < D; d += blockDim.x) {
        if (d < a.n_rot) continue;
        dst[d] = (scale * mean_at(d)) * a.gamma[d];
    }
    for (int64_t i = tid; i < half; i += blockDim.x) {
        const float av = (scale * mean_at(i)) * a.gamma[i];
        const float bv = (scale * mean_at(i + half)) * a.gamma[i + half];
        float oa = 0.0f, ob = 0.0f;
        rope_neox_pair(av, bv, a.cos_tab[rot_pos * half + i], a.sin_tab[rot_pos * half + i], oa, ob);
        dst[i] = oa;
        dst[i + half] = ob;
    }
}

// What the chunk's appends leave behind them: the tail's cells, the dead key after the last pooled block (`pooled`
// of them, 0 for none) and that block's position.  Runs after the blocks kernel, which reads the tail of before.
__global__ void qsa_index_tail_kernel(QsaIndexKernelArgs a, int64_t first_cell, int64_t pooled) {
    const int64_t D = a.idx_dim;
    const int64_t R = a.idx_block;
    const int tid = threadIdx.x;
    for (int64_t row = a.rows > R ? a.rows - R : 0; row < a.rows; ++row) {
        const int64_t slot = (first_cell + row) % R;
        if (slot == R - 1) continue;
        for (int64_t d = tid; d < D; d += blockDim.x) a.tail[slot * D + d] = fp16_bits_to_f32(f32_to_fp16(a.raw_k[row * D + d]));
    }
    if (pooled <= 0) return;
    const int64_t last = first_cell / R + pooled - 1;
    float* spare = a.pooled + (last + 1) * a.pooled_stride;
    for (int64_t d = tid; d < D; d += blockDim.x) spare[d] = a.dead[d];
    if (tid == 0) a.block_pos[0] = static_cast<int32_t>(static_cast<int64_t>(a.pos_base) + last * R);
}

bool shape_index_ok(const QsaShape& s, std::string& why) {
    if (s.idx_dim <= 0) { why = "idx_dim must be positive"; return false; }
    if (s.idx_block < 2) { why = "idx_block must be >= 2"; return false; }
    if (s.n_rot <= 0 || (s.n_rot & 1) != 0 || s.n_rot > s.idx_dim) {
        why = "n_rot must be positive, even and <= idx_dim";
        return false;
    }
    return true;
}

}  // namespace

namespace cuda {

Result qsa_index_append_op(backend::Device&, const QsaIndexPlan& plan, const QsaIndexArgs& args) {
    std::string why;
    if (!shape_index_ok(plan.shape, why)) return err("qsa_index_append: " + why);
    if (!valid_eps_positive(plan.eps)) return err("qsa_index_append: eps must be finite and > 0");
    if (args.buffers.max_cells <= 0) return err("qsa_index_append: max_cells must be positive");
    if (args.buffers.pooled_stride < plan.shape.idx_dim)
        return err("qsa_index_append: pooled_stride must be >= idx_dim");
    if (args.pos_base < 0) return err("qsa_index_append: pos_base must be >= 0");
    if (static_cast<int64_t>(args.pos_base) + args.buffers.max_cells > std::numeric_limits<int32_t>::max())
        return err("qsa_index_append: pos_base + max_cells overflows int32");
    if (args.rows < 0) return err("qsa_index_append: negative rows");
    if (args.rows == 0) return {};
    if (args.raw_k == nullptr || plan.idx_k_norm == nullptr || args.cos_tab == nullptr || args.sin_tab == nullptr)
        return err("qsa_index_append: null raw_k/idx_k_norm/cos_tab/sin_tab");
    if (args.buffers.tail == nullptr || args.buffers.dead == nullptr || args.buffers.pooled == nullptr ||
        args.buffers.block_pos == nullptr)
        return err("qsa_index_append: null tail/dead/pooled/block_pos");

    QsaIndexKernelArgs ka{args.raw_k,
                          args.pos_dev,
                          args.pos_base,
                          plan.idx_k_norm,
                          plan.eps,
                          args.buffers.tail,
                          args.buffers.dead,
                          args.buffers.pooled,
                          args.buffers.pooled_stride,
                          args.buffers.block_pos,
                          args.cos_tab,
                          args.sin_tab,
                          args.rows,
                          plan.shape.idx_dim,
                          plan.shape.idx_block,
                          plan.shape.n_rot,
                          args.buffers.max_cells};
    const cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    const int64_t block = plan.shape.idx_block, c0 = args.first_cell;
    if (c0 >= 0 && block > 1 && args.rows > block && c0 + args.rows <= args.buffers.max_cells) {
        if (c0 == 0) {   // the first cell's own key, which the dead key keeps
            QsaIndexKernelArgs one = ka;
            one.rows = 1;
            qsa_index_append_kernel<<<1, 256, 0, stream>>>(one);
        }
        const int64_t pooled = (c0 + args.rows) / block - c0 / block;
        if (pooled > 0) qsa_index_pool_blocks_kernel<<<static_cast<unsigned>(pooled), 256, 0, stream>>>(ka, c0);
        qsa_index_tail_kernel<<<1, 256, 0, stream>>>(ka, c0, pooled);
    } else {
        qsa_index_append_kernel<<<1, 256, 0, stream>>>(ka);
    }
    return launch_check("qsa_index_append");
}

void load_qsa_index_kernels() { oldgpu::load_kernels(qsa_index_append_kernel, qsa_index_pool_blocks_kernel, qsa_index_tail_kernel); }

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
