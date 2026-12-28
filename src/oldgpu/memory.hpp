// src/oldgpu/memory.hpp - device memory of one card's part of a model, and a pack's tensors loaded into it in the types
// the dense products take (dense.hpp).
#pragma once

#include "oldgpu/dense.hpp"
#include "oldgpu/gqa.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::oldgpu {

/// A pack's tensor in host memory; `type` is a backend::QuantFormat.
struct PackTensor {
    int type = -1;
    const uint8_t* at = nullptr;
    uint64_t bytes = 0;
};
/// A pack's tensor by name; false where the pack has none.
using Tensors = std::function<bool(const std::string& name, PackTensor& out)>;

/// A tensor of a pack that is a matrix of n_out rows, or the `part`-th of `parts` blocks of n_in columns of one.
struct MatrixName {
    std::string name;
    int64_t n_out = 0;
    int part = 0, parts = 1;
};

bool good(cudaError_t e, const char* what, std::string& err);

/// While `counting`, take() adds up and gives nothing.
class Memory {
public:
    Memory() = default;
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    template <class T>
    bool take(T*& p, size_t count, const std::string& what, std::string& err) {
        void* v = nullptr;
        if (!bytes(v, count * sizeof(T), what, err)) return false;
        p = static_cast<T*>(v);
        return true;
    }
    /// Page-locked, for every card.
    template <class T>
    bool take_host(T*& p, size_t count, std::string& err) {
        void* v = nullptr;
        if (!host_bytes(v, count * sizeof(T), err)) return false;
        p = static_cast<T*>(v);
        return true;
    }
    /// A tensor of the pack: `n` values of F32 or BF16, `plus` added to each; a matrix (one in a newer card's form by rows()), or the `part`-th of
    /// `parts` blocks of n_in columns of one. find() leaves the matrix in host memory.
    bool f32(const Tensors& pack, const std::string& name, int64_t n, const float*& out, std::string& err, float plus = 0.0f);
    bool matrix(const Tensors& pack, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int part = 0, int parts = 1);
    bool find(const Tensors& pack, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int parts = 1);
    /// n_out rows from `first` on of a matrix of `rows` rows in a newer card's form (pack_form.hpp), `name`.weight with
    /// `name`.scale, or the `part`-th of `parts` blocks of n_in columns of them; without `card` they stay in `made`.
    bool rows(const Tensors& pack, const std::string& name, int64_t rows, int64_t first, int64_t n_out, int64_t n_in, bool card, Matrix& out, std::string& err,
              int part = 0, int parts = 1);
    std::vector<std::vector<uint8_t>> made;
    /// Matrices of n_in columns one behind the other in the card's memory. stack() makes one matrix of those that share a type:
    /// a product then gives the outputs of all, one after the other in a row; `at`: each result's first output.
    bool join(const Tensors& pack, const std::vector<MatrixName>& names, int64_t n_in, std::vector<Matrix>& out, std::string& err);
    bool stack(const Tensors& pack, const std::vector<MatrixName>& names, int64_t n_in, std::vector<Matrix>& out, std::vector<int64_t>& at, std::string& err);
    /// The keys' and values' cells of a layer, `cap` of `width` values each, all zero: a tensor-core attention multiplies the
    /// cells after the last row by zero too, which an Inf left in fresh memory would not survive.
    bool cells(gqa::Cells& kv, int64_t cap, size_t width, std::string& err);
    /// The rotary tables of `positions` positions.
    bool rope(int head_dim, float base, int64_t positions, gqa::Rope& out, std::string& err);
    uint64_t counted() const { return counted_; }
    bool counting = false;
    int device = 0;
    Dense::Room room;              ///< what the matrices taken ask of the products

private:
    bool bytes(void*& p, size_t n, const std::string& what, std::string& err);
    bool host_bytes(void*& p, size_t n, std::string& err);
    uint64_t counted_ = 0;
    std::vector<void*> owned_, owned_host_;
};

/// Whether a tensor is a matrix in a newer card's form, which rows() reads.
bool newer_form(const Tensors& pack, const std::string& name);
/// Such a matrix `name`.weight of [rows][n_in] and the FP32 scale beside it; false with `err` where the pack has no such one.
bool find_form(const Tensors& pack, const std::string& name, int64_t rows, int64_t n_in, PackTensor& out, float& scale, std::string& err);

}  // namespace basalt::oldgpu
