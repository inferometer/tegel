// src/models/museglimmer/oldgpu/codebook.hpp - one of the drafter's selector codebooks: a row of values a token, in host memory
// in the type the pack stores it in.
#pragma once

#include "backend/common/cpu_expert_quant.hpp"
#include "models/museglimmer/pack.hpp"

namespace basalt::models::museglimmer::oldgpu {

class Codebook {
public:
    bool open(const Pack& pack, const uint8_t* file, const std::string& name, int64_t tokens, int rank, std::string& err) {
        namespace cpu = backend::common::cpu_detail;
        const TensorRef* t = pack.find(name);
        if (t == nullptr) return err = "the pack lacks " + name, false;
        type_ = backend::quant_format_from_type(static_cast<uint16_t>(t->type));
        rank_ = rank;
        if (!cpu::format_geometry(type_, elems_, bytes_) || rank % elems_ != 0 || t->bytes != static_cast<uint64_t>(tokens) * row_bytes())
            return err = name + " (type " + std::to_string(t->type) + ", " + std::to_string(t->bytes) + " bytes) is no codebook of " + std::to_string(tokens) +
                         " rows of " + std::to_string(rank) + " values", false;
        w_ = file + t->offset;
        return true;
    }
    void row(int32_t token, float* out) const {
        const uint8_t* at = w_ + static_cast<size_t>(token) * row_bytes();
        for (int i = 0; i < rank_; ++i) out[i] = backend::common::cpu_detail::decode_elem(type_, at + i / elems_ * bytes_, i % elems_);
    }

private:
    size_t row_bytes() const { return static_cast<size_t>(rank_ / elems_) * static_cast<size_t>(bytes_); }
    const uint8_t* w_ = nullptr;
    backend::QuantFormat type_ = backend::QuantFormat::Unknown;
    int rank_ = 0, elems_ = 1, bytes_ = 0;
};

}  // namespace basalt::models::museglimmer::oldgpu
