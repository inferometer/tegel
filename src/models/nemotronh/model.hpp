// src/models/nemotronh/model.hpp - the Nemotron-H / Cascade 3 loader and backend-stage session host.
//
// plan() validates the .basalt pack, resolves every non-expert weight through the selected old-GPU backend codec
// (Q8_0/F32 dense weights and the ungated ReLU^2 shared expert), maps the host-backed routed expert section and warms
// the T0 stage plans. attach() creates the single session. The old-GPU backends provide AttentionOps (NoPE, fp16 KV),
// MixerOps (Mamba-2, no dt clamp), RouterOps/MoeOps (ungated ReLU^2, host-backed routed experts via the CPU expert
// path) and HeadOps/SampleOps; the model owns only the embedding gather and RMSNorm/residual glue.
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/nemotronh/meta.hpp"
#include "models/nemotronh/pack.hpp"
#include "models/nemotronh/plan.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

/// One layer's prepared stage plan and the glue pointers it needs. Only the member matching `kind` is populated.
struct LayerRuntime {
    char kind = '?';
    const float* attn_norm = nullptr;      ///< device F32 [n_embd]
    int stage_index = -1;                  ///< Mamba order / attention order among same-kind layers
    backend::MixerPlan mixer;
    backend::AttentionPlan attention;
    backend::MoePlan moe;
};

class NemotronSession;

class NemotronModel final : public model::LoadedModel {
public:
    NemotronModel();
    ~NemotronModel() override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    backend::Device& device() const { return *device_; }
    backend::Device* device_or_null() const { return device_; }
    const std::vector<LayerRuntime>& layers() const { return layers_; }
    const backend::HeadPlan& head_plan() const { return head_; }
    const backend::SamplePlan& sample_template() const { return sample_; }
    int mamba_layer_count() const { return mamba_count_; }
    int attention_layer_count() const { return attention_count_; }
    int64_t mamba_layer_state_bytes() const { return pack_.geo.mamba_layer_state_bytes(); }
    const uint8_t* embedding_data() const { return embedding_data_; }
    int64_t embedding_type() const { return embedding_type_; }
    int64_t embedding_rows() const { return embedding_rows_; }
    int64_t embedding_cols() const { return embedding_cols_; }
    int64_t embedding_row_bytes() const { return embedding_row_bytes_; }
    /// Host-side dequantisation of `rows` token rows into FP32 (the embedding table is pack-mapped host memory).
    bool gather_embedding(const int32_t* tokens, int rows, float* out, std::string& err) const;

private:
    bool resolve_tensor(const std::string& name, int64_t rows, int64_t cols, backend::TensorRole role,
                        backend::WeightPlan& out, std::string& err);
    bool upload_f32(const std::string& name, int64_t count, const float*& out, std::string& err);
    void release_weights();

    Pack pack_;
    model::ModelDesc desc_;
    std::unique_ptr<backend::Device> owned_device_;
    backend::Device* device_ = nullptr;
    platform::MappedFile map_;
    int64_t context_ = 0;
    std::vector<LayerRuntime> layers_;
    int mamba_count_ = 0, attention_count_ = 0;
    backend::HeadPlan head_;
    backend::SamplePlan sample_;
    std::vector<backend::WeightPlan*> weight_slots_;
    std::vector<void*> small_allocs_;
    const uint8_t* embedding_data_ = nullptr;
    int64_t embedding_type_ = 0, embedding_rows_ = 0, embedding_cols_ = 0, embedding_row_bytes_ = 0;
    bool packed_ = false;
};

/// Creates a session over a successfully attached model; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(NemotronModel& model, std::string& err);

}  // namespace basalt::models::nemotronh
