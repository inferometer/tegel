// src/oldgpu/row_experts_int16.cu - see row_experts_int16.hpp.
#include "oldgpu/row_experts_int16.hpp"

#include "backend/common/cpu_int16_rows.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "oldgpu/q8_block.cuh"
#include "oldgpu/q8_rows.hpp"
#include "oldgpu/row_steps.cuh"

#include <algorithm>

namespace basalt::oldgpu {
namespace {

constexpr int kGroup = row::kGroup, kWords = Q16Codes::kWords, kMost = 32639;
constexpr int kChains = 64;

/// What the rows of a launch are: a gated expert's gate and up rows side by side; an ungated one's up rows; one of a gated one's
/// two matrices whose types differ, first the gate's values, then the up rows' that make them the activated ones; down rows.
enum class Rows { GateUp, Up, GateAlone, UpAlone, Down };

struct IntStep {
    const mx::Item* many;       ///< the items on the card, or null: they are in few
    mx::Item few[kItemsInLaunch];
    int n2, blocks;             ///< runs of two items, before those of one; blocks of a run
    size_t at, up_from_gate;
    int64_t row_bytes;
    int cols, n_out;
    const uint4* x;             ///< codes by the item's row, or by item for down rows
    float* out;                 ///< by item, or by the item's dst for down rows
    Rows rows;
    ExpertActivation act;
    __device__ __forceinline__ mx::Item item(int i) const { return many != nullptr ? many[i] : few[i]; }
};

/// q16_codes' groups alone, for rows of whole groups one after the other: four threads a group.
__global__ void group_codes_kernel(const float* __restrict__ x, int64_t n, uint4* __restrict__ to) {
    const int64_t p = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (p >= n) return;
    const float4 a = reinterpret_cast<const float4*>(x + p)[0], b = reinterpret_cast<const float4*>(x + p)[1];
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t bits = 0;   // infinity and NaN are the largest, and the group's scale is then no number either
#pragma unroll
    for (int i = 0; i < 8; ++i) bits = max(bits, basalt::kernels::magnitude_bits(v[i]));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 1)), bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 2));
    const float most = __uint_as_float(bits);
    const float to_code = most > 0.0f ? static_cast<float>(kMost) / most : 0.0f;
    uint32_t h[2] = {}, l[2] = {};
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = min(kMost, max(-kMost, static_cast<int>(rintf(v[i] * to_code))));
        sum += c;
        h[i >> 2] |= (static_cast<uint32_t>((c + 128) >> 8) & 255u) << (8 * (i & 3)), l[i >> 2] |= (static_cast<uint32_t>(c) & 255u) << (8 * (i & 3));
    }
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    const int other = __shfl_xor_sync(0xFFFFFFFFu, sum, 2), quarter = threadIdx.x & 3;
    uint4* g = to + p / kGroup * kWords;
    reinterpret_cast<uint2*>(g)[quarter] = make_uint2(h[0], h[1]), reinterpret_cast<uint2*>(g + 2)[quarter] = make_uint2(l[0], l[1]);
    if (quarter == 0) g[4] = make_uint4(__float_as_uint(most / static_cast<float>(kMost)), static_cast<uint32_t>(sum), static_cast<uint32_t>(other), 0u);
}
void group_codes(cudaStream_t s, const float* x, int64_t n, uint4* to) {
    group_codes_kernel<<<static_cast<unsigned>((n + 1023) / 1024), 128, 0, s>>>(x, n, to);
}

/// Block `block` of J tokens of one expert from item i on. R threads own a matrix row, each a chain; with fewer groups in a row
/// than chains the others stay empty.
template <QuantFormat F, int R, int J>
__device__ __forceinline__ void int_block(const IntStep& s, const uint16_t* table, int block, int i, float (*part)[2]) {
    const int t = threadIdx.x, own = t / R, groups = s.cols / kGroup;
    const bool pair = s.rows == Rows::GateUp;
    const int o = pair ? block : block * (128 / R) + own;
    const bool live = o < s.n_out;
    mx::Item item[J];
    const uint4* x[J];
#pragma unroll
    for (int j = 0; j < J; ++j) item[j] = s.item(i + j), x[j] = s.x + static_cast<int64_t>(s.rows == Rows::Down ? i + j : item[j].row) * groups * kWords;
    const uint8_t* w = item[0].blob + s.at + (pair && own != 0 ? s.up_from_gate : 0) + static_cast<int64_t>(live ? o : 0) * s.row_bytes;
    float acc[J] = {};
    for (int g = t % R; g < groups; g += R) {
        const uint8_t* b = w + (g >> 3) * row::kQ8Bytes<F>;
        uint32_t v[8];
        int f[2], m[2] = {};
        row::q8_group<F, true>(b, table, g & 7, v, f);
        const float unit = row::q8_unit<F>(b, g & 7);
        float unit_min = 0.0f;
        if constexpr (row::kQ8Min<F>) row::Q8Span<F>::mins(b, g & 7, m), unit_min = -row::Q8Span<F>::unit_min(b);
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const uint4* c = x[j] + g * kWords;
            const uint4 last = c[4];
            const row::Q16Group codes{{c[0], c[1]}, {c[2], c[3]}, __uint_as_float(last.x), {static_cast<int>(last.y), static_cast<int>(last.z)}};
            acc[j] = fmaf(unit * codes.d, row::exact<F>(v, f, codes), acc[j]);
            if constexpr (row::kQ8Min<F>) acc[j] = fmaf(unit_min * codes.d, row::lower(m, codes), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
#pragma unroll
        for (int m = 1; m < (R < 32 ? R : 32); m *= 2) acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], m);
        if constexpr (R <= 32) {   // down rows
            if (t % R == 0 && live) s.out[static_cast<int64_t>(item[j].dst) * s.n_out + o] = acc[j];
        } else if ((t & 31) == 0) part[t >> 5][j] = acc[j];
    }
    if constexpr (R == kChains) {
        __syncthreads();
        if (t >= 2 * J) return;   // a thread a token and row
        const int j = t >> 1, side = t & 1, r = pair ? block : 2 * block + side;
        const float v = part[2 * side][j] + part[2 * side + 1][j];
        if (r >= s.n_out || (pair && side != 0)) return;
        float& to = s.out[static_cast<int64_t>(s.rows == Rows::Down ? s.item(i + j).dst : i + j) * s.n_out + r];
        switch (s.rows) {
            case Rows::GateUp: to = activated(v, part[2][j] + part[3][j], s.act); break;
            case Rows::Up: to = activated(v, s.act); break;
            case Rows::UpAlone: to = activated(to, v, s.act); break;
            default: to = v; break;
        }
    }
}

template <QuantFormat F, int R>
__global__ void __launch_bounds__(128) int_step_kernel(IntStep s, const uint16_t* __restrict__ table) {
    __shared__ float part[4][2];
    const int run = static_cast<int>(blockIdx.x) / s.blocks, block = static_cast<int>(blockIdx.x) % s.blocks;
    if (run < s.n2) int_block<F, R, 2>(s, table, block, 2 * run, part);
    else int_block<F, R, 1>(s, table, block, run + s.n2, part);
}

template <QuantFormat F>
bool int_launch(cudaStream_t s, IntStep& p, int runs, int device) {
    const uint16_t* t = q8_table(F, device);
    if (t == nullptr) return false;
    const int groups = p.cols / kGroup, own = p.rows == Rows::GateUp ? 1 : p.rows != Rows::Down || groups > 32 ? 2 : groups > 16 ? 4 : 8;
    p.blocks = (p.n_out + own - 1) / own;
    const auto grid = static_cast<unsigned>(p.blocks * runs);
    if (own <= 2) int_step_kernel<F, kChains><<<grid, 128, 0, s>>>(p, t);
    else if (own == 4) int_step_kernel<F, 32><<<grid, 128, 0, s>>>(p, t);
    else int_step_kernel<F, 16><<<grid, 128, 0, s>>>(p, t);
    return true;
}

bool int_launch(int type, cudaStream_t s, IntStep& p, int runs, int device) {
    const auto f = backend::quant_format_from_type(static_cast<uint16_t>(type));
    p.row_bytes = static_cast<int64_t>(p.cols / backend::lowbit::block_elems(f)) * backend::lowbit::block_bytes(f);
    switch (f) {
#define TAKE(F) \
    case QuantFormat::F: return int_launch<QuantFormat::F>(s, p, runs, device);
        TAKE(IQ1_S) TAKE(IQ1_M) TAKE(IQ2_XXS) TAKE(IQ2_XS) TAKE(IQ2_S) TAKE(IQ3_XXS) TAKE(IQ3_S) TAKE(IQ4_XS) TAKE(IQ4_NL)
        TAKE(Q2_K) TAKE(Q3_K) TAKE(Q4_K) TAKE(Q5_K) TAKE(Q6_K) TAKE(Q8_0)
#undef TAKE
        default: return false;
    }
}

}  // namespace

bool experts_int16_take(const ExpertShape& e, const ExpertLayer& l) {
    const auto fits = [](int type, size_t at, int cols) {
        const auto f = backend::quant_format_from_type(static_cast<uint16_t>(type));
        const bool wide = f == QuantFormat::Q4_K || f == QuantFormat::Q5_K;   // read 16 bytes at a time
        return backend::common::int16_rows_take(f, cols) && at % (wide ? 16 : 2) == 0;
    };
    return fits(l.up_type, l.up_at, e.n_in) && (!e.gated || fits(l.gate(), 0, e.n_in)) && fits(l.down_type, l.down_at, e.n_ff);
}

size_t experts_int16_bytes(const ExpertShape& e, int rows, int items) {
    return (static_cast<size_t>(rows) * static_cast<size_t>(e.n_in / kGroup) + static_cast<size_t>(items) * static_cast<size_t>(e.n_ff / kGroup)) * kWords * sizeof(uint4);
}

bool row_experts_int16(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const mx::Item* items, mx::Item* on_card, const mx::Runs& runs,
                       const float* x, int rows, float* h, float* out, void* code_room, std::string& err) {
    const int n = runs.items(), n2 = runs.n2 + 2 * runs.n4, all = n2 + runs.n1;
    if (n <= 0) return true;
    int device = 0;
    if (runs.n8 != 0 || !experts_int16_take(e, l)) return err = "experts of type " + std::to_string(l.up_type) + " and " + std::to_string(l.down_type) + " have no products with 16-bit inputs", false;
    IntStep p{};
    cudaError_t c = cudaGetDevice(&device);
    if (n <= kItemsInLaunch) std::copy_n(items, n, p.few);
    else if (on_card == nullptr) return err = "the experts' items: no room on the card for " + std::to_string(n), false;
    else if (c == cudaSuccess) c = cudaMemcpyAsync(on_card, items, static_cast<size_t>(n) * sizeof(mx::Item), cudaMemcpyHostToDevice, s), p.many = on_card;
    if (c != cudaSuccess) return err = std::string("the experts' items: ") + cudaGetErrorString(c), false;
    auto* const x_codes = static_cast<uint4*>(code_room);
    uint4* const h_codes = x_codes + static_cast<int64_t>(rows) * (e.n_in / kGroup) * kWords;
    group_codes(s, x, static_cast<int64_t>(rows) * e.n_in, x_codes);
    p.n2 = n2, p.act = act, p.cols = e.n_in, p.n_out = e.n_ff, p.x = x_codes, p.out = h;
    bool ok = true;
    if (e.gated && l.mixed()) {
        p.rows = Rows::GateAlone, ok = int_launch(l.gate(), s, p, all, device);
        p.rows = Rows::UpAlone, p.at = l.up_at, ok = ok && int_launch(l.up_type, s, p, all, device);
    } else {
        p.rows = e.gated ? Rows::GateUp : Rows::Up, p.at = e.gated ? 0 : l.up_at, p.up_from_gate = l.up_at, ok = int_launch(l.up_type, s, p, all, device);
    }
    group_codes(s, h, static_cast<int64_t>(n) * e.n_ff, h_codes);
    p.rows = Rows::Down, p.at = l.down_at, p.cols = e.n_ff, p.n_out = e.n_in, p.x = h_codes, p.out = out;
    ok = ok && int_launch(l.down_type, s, p, all, device);
    if (!ok) return err = "the experts' products with 16-bit inputs: no memory for a type's table", false;
    const cudaError_t last = cudaGetLastError();
    if (last != cudaSuccess) err = std::string("the experts' products with 16-bit inputs: ") + cudaGetErrorString(last);
    return last == cudaSuccess;
}

}  // namespace basalt::oldgpu
