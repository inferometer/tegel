// src/models/nemotronh/session.hpp - one Nemotron-H conversation on the old-GPU stage ops.
//
// The session owns the per-layer Mamba-2 FP32 state (conv history + scan state), the fp16 K/V caches of the NoPE
// attention layers, and the reusable scratch of one prompt chunk / decode row. State advances in place through the
// backend MixerOps/AttentionOps/MoeOps; host-backed routed experts run through the backend's CPU expert bridge.
#pragma once

#include "basalt/backend/ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "models/nemotronh/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

class NemotronSession final : public model::ModelSession {
public:
    explicit NemotronSession(NemotronModel& model);
    ~NemotronSession() override;

    bool init(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks& cb) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;

    int prefill_window_rows() const override { return 0; }
    int max_window() const override { return 1; }
    int max_lookup_window() const override { return 1; }
    int max_verify_window() const override { return 1; }

private:
    static constexpr int kChunkRows = 256;

    bool alloc_fixed(std::string& err);
    void free_buffers();
    bool reset_state(std::string& err);
    bool forward_rows(const int32_t* tokens, int rows, int64_t pos0, bool prompt, bool want_logits, std::string& err);
    bool sample_once(const kernels::SamplerParams* params, const int32_t* history, int history_len,
                     const uint32_t* allow_mask, const float* bias_override, int32_t& token, std::string& err);
    bool ensure_lazy(void*& ptr, size_t& cap, size_t need, const char* what, std::string& err);
    backend::KvCacheView kv_view(const LayerRuntime& L) const;

    NemotronModel& m_;
    const Geometry& g_;
    int dev_ = -1;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    void* mamba_state_ = nullptr;
    uint64_t mamba_state_bytes_ = 0;
    void* kv_ = nullptr;
    uint64_t kv_layer_elems_ = 0;
    float *x_ = nullptr, *xn_ = nullptr, *tmp_ = nullptr;
    uint8_t* scratch_ = nullptr;
    uint64_t scratch_bytes_ = 0;
    float* logits_ = nullptr;
    int32_t* pick_ = nullptr;
    float* sample_scratch_ = nullptr;
    uint64_t sample_scratch_bytes_ = 0;
    float* embed_host_ = nullptr;
    int64_t max_rows_ = kChunkRows;

    void* bias_dev_ = nullptr;
    size_t bias_cap_ = 0;
    void* resample_bias_dev_ = nullptr;
    size_t resample_bias_cap_ = 0;
    uint32_t* mask_dev_ = nullptr;
    size_t mask_cap_ = 0;
    int32_t* history_dev_ = nullptr;
    size_t history_cap_ = 0;

    bool bias_on_ = false;
    bool fresh_ = true;
    bool have_logits_ = false;
    int64_t state_pos_ = 0;
    int32_t last_pick_ = -1;
    kernels::SamplerParams last_params_{};
    bool have_last_params_ = false;
    std::vector<int32_t> history_copy_;
};

/// Creates a session over a planned/attached model; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(NemotronModel& model, std::string& err);

}  // namespace basalt::models::nemotronh
