// src/oldgpu/memory.cpp - see memory.hpp.
#include "oldgpu/memory.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"
#include "oldgpu/pack_form.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace basalt::oldgpu {

namespace {
constexpr int kF32 = 0;
}  // namespace

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

Memory::~Memory() {
    if (owned_.empty() && owned_host_.empty()) return;
    const core::OnDevice on(device);
    for (void* p : owned_) backend::WeightMemory::instance().free(p);
    for (void* p : owned_host_) cudaFreeHost(p);
}

bool Memory::bytes(void*& p, size_t n, const std::string& what, std::string& err) {
    if (counting) return counted_ += n + backend::WeightMemory::kAlign, true;
    if (!good(backend::WeightMemory::instance().alloc(&p, n), what.c_str(), err)) return false;
    owned_.push_back(p);
    return true;
}

bool Memory::host_bytes(void*& p, size_t n, std::string& err) {
    if (counting) return true;
    if (!good(cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable), "page-locked memory", err)) return false;
    owned_host_.push_back(p);
    return true;
}

bool Memory::cells(gqa::Cells& kv, int64_t cap, size_t width, std::string& err) {
    const size_t n = static_cast<size_t>(cap) * width;
    uint16_t *k = nullptr, *v = nullptr;
    if (!take(k, n, "the KV cache", err) || !take(v, n, "the KV cache", err)) return false;
    kv.k = k, kv.v = v, kv.cap = cap;
    return counting || (good(cudaMemset(k, 0, 2 * n), "the KV cache", err) && good(cudaMemset(v, 0, 2 * n), "the KV cache", err));
}

bool Memory::f32(const Tensors& pack, const std::string& name, int64_t n, const float*& out, std::string& err, float plus) {
    PackTensor t;
    const bool held = pack(name, t), halves = held && t.type == kBf16;
    if (!held || (t.type != kF32 && !halves) || t.bytes != static_cast<uint64_t>(n) * (halves ? 2 : 4))
        return err = !held ? "the pack lacks " + name : name + " is not F32 or BF16 of " + std::to_string(n) + " values", false;
    float* d = nullptr;
    if (!take(d, static_cast<size_t>(n), name, err)) return false;
    out = d;
    if (counting) return true;
    std::vector<float> wide(static_cast<size_t>(n));
    if (!halves) std::memcpy(wide.data(), t.at, wide.size() * 4);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = (halves ? bf16_to_fp32(read_u16(t.at + 2 * i)) : wide[i]) + plus;
    return good(cudaMemcpy(d, wide.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice), name.c_str(), err);
}

bool newer_form(const Tensors& pack, const std::string& name) {
    PackTensor t;
    return pack(name, t) && block_type(t.type) != t.type;
}

bool find_form(const Tensors& pack, const std::string& name, int64_t rows, int64_t n_in, PackTensor& t, float& scale, std::string& err) {
    PackTensor s;
    if (!pack(name + ".weight", t)) return err = "the pack lacks " + name + ".weight", false;
    if (!has_blocks(t.type, rows, n_in) || t.bytes != form_bytes(t.type, rows, n_in))
        return err = name + ".weight (type " + std::to_string(t.type) + ") is no matrix of " + std::to_string(rows) + " x " + std::to_string(n_in) + " with products here", false;
    if (!pack(name + ".scale", s) || s.type != kF32 || s.bytes != 4) return err = name + ".scale is missing or not one F32", false;
    std::memcpy(&scale, s.at, 4);
    return true;
}

bool Memory::rows(const Tensors& pack, const std::string& name, int64_t rows, int64_t first, int64_t n_out, int64_t n_in, bool card, Matrix& out, std::string& err,
                  int part, int parts) {
    PackTensor t;
    if (!find_form(pack, name, rows, n_in * parts, t, out.scale, err)) return false;
    out.type = block_type(t.type), out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    out.tail = matrix_tail(out.type, n_in);
    room.need(out.type, out.n_in);
    const size_t held = matrix_bytes(out.type, n_out, n_in);
    if (held == 0 || held * static_cast<size_t>(parts) != matrix_bytes(out.type, n_out, n_in * parts))
        return err = name + ".weight has no products as " + std::to_string(parts) + " blocks of " + std::to_string(n_in) + " columns", false;
    uint8_t* d = nullptr;
    if (card && !take(d, held + out.tail, name, err)) return false;
    out.w = d;
    if (counting) return true;
    std::vector<uint8_t> blocks(held * static_cast<size_t>(parts));
    to_blocks(t.type, t.at, rows, n_in * parts, first, n_out, blocks.data());
    if (parts > 1) {   // a row's blocks lie side by side
        const size_t row = held / static_cast<size_t>(n_out);
        for (size_t r = 0; r < static_cast<size_t>(n_out); ++r)
            std::memmove(blocks.data() + r * row, blocks.data() + (r * static_cast<size_t>(parts) + static_cast<size_t>(part)) * row, row);
        blocks.resize(held);
    }
    if (!find_top(blocks.data(), out)) return err = name + ": its values span more than the FP16 products hold", false;
    if (!card) return made.push_back(std::move(blocks)), out.w = made.back().data(), true;
    return good(cudaMemcpy(d, blocks.data(), held, cudaMemcpyHostToDevice), name.c_str(), err) && (out.tail == 0 || good(cudaMemset(d + held, 0, out.tail), name.c_str(), err));
}

bool Memory::find(const Tensors& pack, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int parts) {
    PackTensor t;
    if (!pack(name, t)) return err = "the pack lacks " + name, false;
    const uint64_t held = matrix_bytes(t.type, n_out, n_in), stored = matrix_bytes(t.type, n_out, n_in * parts);
    if (held == 0 || held * static_cast<uint64_t>(parts) != stored || t.bytes != stored)
        return err = name + " (type " + std::to_string(t.type) + ", " + std::to_string(t.bytes) + " bytes) has no products as [" + std::to_string(n_out) + "][" +
                     std::to_string(n_in * parts) + "]", false;
    out.type = t.type, out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    out.tail = matrix_tail(t.type, n_in);
    out.w = t.at;
    room.need(out.type, out.n_in);
    return true;
}

bool Memory::matrix(const Tensors& pack, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int part, int parts) {
    std::vector<Matrix> one;
    if (!join(pack, {{name, n_out, part, parts}}, n_in, one, err)) return false;
    out = one.front();
    return true;
}

bool Memory::join(const Tensors& pack, const std::vector<MatrixName>& names, int64_t n_in, std::vector<Matrix>& out, std::string& err) {
    out.assign(names.size(), {});
    std::vector<std::vector<uint8_t>> cut(names.size());
    size_t all = 0, tail = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& [name, n_out, part, parts] = names[i];
        Matrix& m = out[i];
        if (newer_form(pack, name)) {
            if (!rows(pack, name.substr(0, name.rfind('.')), n_out, 0, n_out, n_in, false, m, err, part, parts)) return false;
            if (!counting) cut[i] = std::move(made.back()), made.pop_back(), m.w = cut[i].data();
        } else {
            if (!find(pack, name, n_out, n_in, m, err, parts)) return false;
            const size_t held = matrix_bytes(m.type, n_out, n_in), row = held / static_cast<size_t>(n_out);
            if (parts > 1 && !counting) {   // a row's blocks lie side by side
                cut[i].resize(held);
                for (size_t r = 0; r < static_cast<size_t>(n_out); ++r)
                    std::memcpy(cut[i].data() + r * row, m.w + (r * static_cast<size_t>(parts) + static_cast<size_t>(part)) * row, row);
                m.w = cut[i].data();
            }
            if (!counting && !find_top(m.w, m)) return err = name + ": its values span more than the FP16 products hold", false;
        }
        all += matrix_bytes(m.type, n_out, n_in), tail = std::max(tail, m.tail);
    }
    uint8_t* d = nullptr;
    if (!take(d, all + tail, names.front().name, err)) return false;
    for (size_t i = 0; i < names.size(); ++i) {
        Matrix& m = out[i];
        const size_t held = matrix_bytes(m.type, m.n_out, n_in);
        if (held % 16 != 0 && i + 1 < names.size()) return err = names[i].name + ": no matrix can lie behind its rows", false;
        if (!counting && !good(cudaMemcpy(d, m.w, held, cudaMemcpyHostToDevice), names[i].name.c_str(), err)) return false;
        m.w = d;
        if (!counting) d += held;
    }
    return counting || tail == 0 || good(cudaMemset(d, 0, tail), names.back().name.c_str(), err);
}

bool Memory::stack(const Tensors& pack, const std::vector<MatrixName>& names, int64_t n_in, std::vector<Matrix>& out, std::vector<int64_t>& at, std::string& err) {
    std::vector<Matrix> each;
    if (!join(pack, names, n_in, each, err)) return false;
    out.clear(), at.clear();
    std::vector<std::vector<float>> scales;
    int64_t before = 0;
    for (const Matrix& m : each) {
        if (out.empty() || out.back().type != m.type) out.push_back(m), at.push_back(before), scales.emplace_back();
        else out.back().n_out += m.n_out, out.back().top = std::max(out.back().top, m.top);
        scales.back().insert(scales.back().end(), static_cast<size_t>(m.n_out), m.scale);
        before += m.n_out;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const std::vector<float>& s = scales[i];
        if (std::all_of(s.begin(), s.end(), [&](float v) { return v == s.front(); })) continue;
        float* d = nullptr;
        if (!take(d, s.size(), "the matrices' scales", err) || (!counting && !good(cudaMemcpy(d, s.data(), s.size() * 4, cudaMemcpyHostToDevice), "the matrices' scales", err))) return false;
        out[i].scale = 1.0f, out[i].scales = d;
    }
    return true;
}

bool Memory::rope(int head_dim, float base, int64_t positions, gqa::Rope& out, std::string& err) {
    const char* what = "the rotary tables";
    float *lo = nullptr, *hi = nullptr;
    const size_t lo_n = gqa::rope_lo_floats(head_dim), hi_n = gqa::rope_hi_floats(head_dim, positions);
    if (!take(lo, lo_n, what, err) || !take(hi, hi_n, what, err)) return false;
    out = {lo, hi};
    if (counting) return true;
    std::vector<float> a(lo_n), b(hi_n);
    gqa::rope_tables(head_dim, head_dim / 2, base, positions, a.data(), b.data());
    return good(cudaMemcpy(lo, a.data(), lo_n * 4, cudaMemcpyHostToDevice), what, err) &&
           good(cudaMemcpy(hi, b.data(), hi_n * 4, cudaMemcpyHostToDevice), what, err);
}

}  // namespace basalt::oldgpu
