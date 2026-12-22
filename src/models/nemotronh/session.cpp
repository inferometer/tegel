// src/models/nemotronh/session.cpp - Nemotron-H decode/prompt session over the old-GPU backend stage ops.
#include "models/nemotronh/session.hpp"

#include "basalt/core/on_device.hpp"
#include "models/nemotronh/glue.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::models::nemotronh {
namespace {

model::Result err_result(const std::string& what) { return {model::Status::Error, "nemotronh: " + what}; }
model::Result refused_result(const std::string& what) { return {model::Status::Refused, "nemotronh: " + what}; }
const char* cuda_text(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s != nullptr ? s : "unknown CUDA error";
}

}  // namespace

NemotronSession::NemotronSession(NemotronModel& model) : m_(model), g_(model.geo()) {}

NemotronSession::~NemotronSession() { free_buffers(); }

void NemotronSession::free_buffers() {
    if (dev_ >= 0) {
        const core::OnDevice on(dev_);
        if (stream_ != nullptr) cudaStreamSynchronize(stream_);
        for (void* p : bufs_) {
            if (p != nullptr) cudaFree(p);
        }
        bufs_.clear();
        if (embed_host_ != nullptr) cudaFreeHost(embed_host_);
        embed_host_ = nullptr;
        if (bias_dev_ != nullptr) cudaFree(bias_dev_);
        if (resample_bias_dev_ != nullptr) cudaFree(resample_bias_dev_);
        if (mask_dev_ != nullptr) cudaFree(mask_dev_);
        if (history_dev_ != nullptr) cudaFree(history_dev_);
        if (stream_ != nullptr) cudaStreamDestroy(stream_);
    }
    stream_ = nullptr;
    bias_dev_ = resample_bias_dev_ = nullptr;
    mask_dev_ = nullptr;
    history_dev_ = nullptr;
    bias_cap_ = resample_bias_cap_ = mask_cap_ = history_cap_ = 0;
    mamba_state_ = kv_ = nullptr;
    x_ = xn_ = tmp_ = nullptr;
    scratch_ = nullptr;
    logits_ = nullptr;
    pick_ = nullptr;
    sample_scratch_ = nullptr;
}

bool NemotronSession::ensure_lazy(void*& ptr, size_t& cap, size_t need, const char* what, std::string& err) {
    if (need == 0 || need <= cap) return true;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, need);
    if (e != cudaSuccess || p == nullptr) {
        err = std::string("cannot allocate ") + what + ": " + cuda_text(e);
        return false;
    }
    if (ptr != nullptr) cudaFree(ptr);
    ptr = p;
    cap = need;
    return true;
}

bool NemotronSession::alloc_fixed(std::string& err) {
    auto alloc = [&](uint64_t bytes, const char* what) -> void* {
        if (bytes == 0) bytes = 256;
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, static_cast<size_t>(bytes));
        if (e != cudaSuccess || p == nullptr) {
            err = std::string("cannot allocate ") + what + " (" + std::to_string(bytes) + " bytes): " + cuda_text(e);
            return nullptr;
        }
        bufs_.push_back(p);
        return p;
    };
    const int rows = kChunkRows;
    max_rows_ = rows;
    const SessionLayout sl = session_layout(g_, m_.context(), rows);
    (void) sl.hidden_bytes;
    x_ = static_cast<float*>(alloc(sl.hidden_bytes, "x"));
    xn_ = static_cast<float*>(alloc(sl.hidden_bytes, "xn"));
    tmp_ = static_cast<float*>(alloc(sl.hidden_bytes, "tmp"));
    if (x_ == nullptr || xn_ == nullptr || tmp_ == nullptr) return false;

    mamba_state_bytes_ = sl.mamba_state_bytes;
    mamba_state_ = alloc(mamba_state_bytes_, "Mamba state");
    if (mamba_state_ == nullptr) return false;

    kv_layer_elems_ = sl.kv_layer_elems;
    kv_ = alloc(sl.kv_bytes, "fp16 KV cache");
    if (kv_ == nullptr) return false;

    scratch_bytes_ = sl.stage_scratch_bytes;
    scratch_ = static_cast<uint8_t*>(alloc(scratch_bytes_, "stage scratch"));
    if (scratch_ == nullptr) return false;
    sample_scratch_bytes_ = sl.sample_scratch_bytes;
    sample_scratch_ = static_cast<float*>(alloc(sample_scratch_bytes_, "sample scratch"));
    if (sample_scratch_ == nullptr) return false;
    logits_ = static_cast<float*>(alloc(sl.logits_bytes, "logits"));
    if (logits_ == nullptr) return false;
    const int H = g_.n_embd;
    pick_ = static_cast<int32_t*>(alloc(sizeof(int32_t), "pick"));
    if (pick_ == nullptr) return false;
    const cudaError_t he =
        cudaMallocHost(reinterpret_cast<void**>(&embed_host_), static_cast<size_t>(rows) * H * sizeof(float));
    if (he != cudaSuccess || embed_host_ == nullptr) {
        embed_host_ = nullptr;
        err = std::string("cannot allocate pinned embedding staging: ") + cuda_text(he);
        return false;
    }
    return true;
}

bool NemotronSession::init(std::string& err) {
    if (m_.device_or_null() == nullptr) {
        err = "model has no backend device";
        return false;
    }
    dev_ = m_.device().caps().device_index;
    if (dev_ < 0) {
        err = "the Nemotron-H session needs a real CUDA device (host-only device_index=-1 cannot run kernels)";
        return false;
    }
    const core::OnDevice on(dev_);
    const cudaError_t se = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (se != cudaSuccess || stream_ == nullptr) {
        stream_ = nullptr;
        err = std::string("cannot create session stream: ") + cuda_text(se);
        return false;
    }
    if (!alloc_fixed(err)) return false;
    const cudaError_t ze = cudaMemsetAsync(mamba_state_, 0, static_cast<size_t>(mamba_state_bytes_), stream_);
    if (ze != cudaSuccess) {
        err = std::string("cannot clear Mamba state: ") + cuda_text(ze);
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = std::string("initial stream sync failed: ") + cuda_text(cudaGetLastError());
        return false;
    }
    fresh_ = true;
    state_pos_ = 0;
    return true;
}

bool NemotronSession::reset_state(std::string& err) {
    const core::OnDevice on(dev_);
    const cudaError_t e = cudaMemsetAsync(mamba_state_, 0, static_cast<size_t>(mamba_state_bytes_), stream_);
    if (e != cudaSuccess) {
        err = std::string("cannot clear Mamba state: ") + cuda_text(e);
        return false;
    }
    state_pos_ = 0;
    have_logits_ = false;
    fresh_ = false;
    return true;
}

backend::KvCacheView NemotronSession::kv_view(const LayerRuntime& L) const {
    backend::KvCacheView kv;
    kv.format = backend::KvFormat::F16;
    uint16_t* base = static_cast<uint16_t*>(kv_);
    const uint64_t layer_elems = kv_layer_elems_;
    uint16_t* k = base + static_cast<uint64_t>(2) * static_cast<uint64_t>(L.stage_index) * layer_elems;
    uint16_t* v = k + layer_elems;
    kv.k = k;
    kv.v = v;
    kv.k_scales = nullptr;
    kv.v_scales = nullptr;
    kv.capacity = 0;
    kv.cell_stride = static_cast<int64_t>(g_.n_head_kv) * g_.head_dim * 2;
    kv.cell0 = 0;
    kv.n_kv = g_.n_head_kv;
    kv.head_dim = g_.head_dim;
    kv.far = backend::KvCacheView::Far{};
    return kv;
}

bool NemotronSession::forward_rows(const int32_t* tokens, int rows, int64_t pos0, bool prompt, bool want_logits,
                                   std::string& err) {
    if (rows <= 0 || rows > max_rows_) {
        err = "forward rows out of range";
        return false;
    }
    if (!m_.gather_embedding(tokens, rows, embed_host_, err)) return false;
    const core::OnDevice on(dev_);
    const int H = g_.n_embd;
    cudaError_t e = cudaMemcpyAsync(x_, embed_host_, static_cast<size_t>(rows) * H * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_);
    if (e != cudaSuccess) {
        err = std::string("embedding H2D copy failed: ") + cuda_text(e);
        return false;
    }
    backend::Device& dev = m_.device();
    const backend::Stream st = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    const backend::Scratch sc{scratch_, scratch_bytes_};
    for (int il = 0; il < g_.n_layers; ++il) {
        const LayerRuntime& L = m_.layers()[static_cast<size_t>(il)];
        backend::Result br = glue::rms_norm_rows(x_, L.attn_norm, xn_, rows, H, g_.rms_eps,
                                                 reinterpret_cast<void*>(stream_));
        if (!br.ok()) {
            err = "layer " + std::to_string(il) + " rmsnorm: " + br.message;
            return false;
        }
        if (L.kind == 'M') {
            if (L.mixer.ops == nullptr || L.mixer.ops->step == nullptr || L.mixer.ops->chunk == nullptr) {
                err = "layer " + std::to_string(il) + " has no Mamba mixer ops";
                return false;
            }
            backend::MixerArgs ma;
            ma.x = xn_;
            ma.out = tmp_;
            ma.rows = rows;
            ma.pos0 = pos0;
            ma.state = static_cast<uint8_t*>(mamba_state_) +
                       static_cast<uint64_t>(L.stage_index) * static_cast<uint64_t>(m_.mamba_layer_state_bytes());
            ma.scratch = sc;
            ma.stream = st;
            br = prompt ? L.mixer.ops->chunk(dev, L.mixer, ma) : L.mixer.ops->step(dev, L.mixer, ma);
        } else if (L.kind == '*') {
            if (L.attention.ops == nullptr || L.attention.ops->prompt == nullptr ||
                L.attention.ops->decode == nullptr) {
                err = "layer " + std::to_string(il) + " has no attention ops";
                return false;
            }
            const backend::KvCacheView kv = kv_view(L);
            if (prompt) {
                backend::AttentionPromptArgs aa;
                aa.x = xn_;
                aa.out = tmp_;
                aa.rows = rows;
                aa.pos0 = pos0;
                aa.kv = kv;
                aa.scratch = sc;
                aa.stream = st;
                br = L.attention.ops->prompt(dev, L.attention, aa);
            } else {
                backend::AttentionDecodeArgs aa;
                aa.x = xn_;
                aa.out = tmp_;
                aa.rows = rows;
                aa.pos0 = pos0;
                aa.pos_dev = nullptr;
                aa.kv = kv;
                aa.tree_mask = nullptr;
                aa.scratch = sc;
                aa.stream = st;
                br = L.attention.ops->decode(dev, L.attention, aa);
            }
        } else if (L.kind == 'E') {
            if (L.moe.ops == nullptr || L.moe.ops->prompt == nullptr || L.moe.ops->decode == nullptr) {
                err = "layer " + std::to_string(il) + " has no MoE ops";
                return false;
            }
            if (prompt) {
                backend::MoePromptArgs ma;
                ma.x = xn_;
                ma.out = tmp_;
                ma.rows = rows;
                ma.pos0 = pos0;
                ma.router_out = nullptr;
                ma.tier = nullptr;
                ma.scratch = sc;
                ma.stream = st;
                br = L.moe.ops->prompt(dev, L.moe, ma);
            } else {
                backend::MoeDecodeArgs ma;
                ma.x = xn_;
                ma.out = tmp_;
                ma.rows = rows;
                ma.router_out = nullptr;
                ma.tier = nullptr;
                ma.scratch = sc;
                ma.stream = st;
                br = L.moe.ops->decode(dev, L.moe, ma);
            }
        } else {
            err = "layer " + std::to_string(il) + " has an unsupported kind";
            return false;
        }
        if (!br.ok()) {
            err = "layer " + std::to_string(il) + " stage: " + br.message;
            return false;
        }
        br = glue::add_rows(tmp_, x_, static_cast<int64_t>(rows) * H, reinterpret_cast<void*>(stream_));
        if (!br.ok()) {
            err = "layer " + std::to_string(il) + " residual add: " + br.message;
            return false;
        }
    }
    if (want_logits) {
        const backend::HeadPlan& hp = m_.head_plan();
        if (hp.ops == nullptr || hp.ops->logits == nullptr) {
            err = "head ops are missing";
            return false;
        }
        backend::HeadArgs ha;
        ha.x = x_ + static_cast<size_t>(rows - 1) * static_cast<size_t>(H);
        ha.logits = logits_;
        ha.rows = 1;
        ha.scratch = sc;
        ha.stream = st;
        const backend::Result hr = hp.ops->logits(dev, hp, ha);
        if (!hr.ok()) {
            err = "head logits: " + hr.message;
            return false;
        }
        have_logits_ = true;
    }
    e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) {
        err = std::string("session stream sync failed: ") + cuda_text(e);
        return false;
    }
    return true;
}

bool NemotronSession::sample_once(const kernels::SamplerParams* params, const int32_t* history, int history_len,
                                  const uint32_t* allow_mask, const float* bias_override, int32_t& token,
                                  std::string& err) {
    const core::OnDevice on(dev_);
    backend::SamplePlan sp = m_.sample_template();
    if (params != nullptr) {
        const bool greedy = params->greedy || params->temperature <= 0.0f;
        if (!greedy) {
            if (params->tfs_z != 0.0f || params->typical_p != 0.0f || params->top_a != 0.0f ||
                params->xtc_prob != 0.0f || params->dyna_low != params->dyna_high ||
                params->smooth_factor != 0.0f || params->min_keep != 1 || params->penalty_freq != 0.0f ||
                params->penalty_present != 0.0f || params->think_temperature >= 0.0f || params->draw_drafts ||
                params->n_drawn > 0) {
                err = "sampler option is not implemented by the backend SampleOps path";
                return false;
            }
        }
        sp.greedy = greedy;
        sp.top_k = params->top_k;
        sp.top_p = params->top_p;
        sp.min_p = params->min_p;
        sp.temperature = params->temperature;
        sp.repetition_penalty = params->penalty_repeat;
        sp.penalty_last_n = params->penalty_last_n;
        sp.seed = params->seed;
    }
    sp.logit_bias = nullptr;
    sp.allow_mask = nullptr;
    const size_t n_vocab_bytes = static_cast<size_t>(g_.n_vocab) * sizeof(float);
    if (bias_override != nullptr) {
        if (!ensure_lazy(resample_bias_dev_, resample_bias_cap_, n_vocab_bytes, "resample bias", err)) return false;
        const cudaError_t e = cudaMemcpyAsync(resample_bias_dev_, bias_override, n_vocab_bytes, cudaMemcpyHostToDevice,
                                              stream_);
        if (e != cudaSuccess) {
            err = std::string("resample bias upload failed: ") + cuda_text(e);
            return false;
        }
        sp.logit_bias = static_cast<const float*>(resample_bias_dev_);
    } else if (bias_on_ && bias_dev_ != nullptr) {
        sp.logit_bias = static_cast<const float*>(bias_dev_);
    }
    if (allow_mask != nullptr) {
        const size_t mask_bytes = ((static_cast<size_t>(g_.n_vocab) + 31u) / 32u) * sizeof(uint32_t);
        void* mp = mask_dev_;
        if (!ensure_lazy(mp, mask_cap_, mask_bytes, "grammar mask", err)) return false;
        mask_dev_ = static_cast<uint32_t*>(mp);
        const cudaError_t e = cudaMemcpyAsync(mask_dev_, allow_mask, mask_bytes, cudaMemcpyHostToDevice, stream_);
        if (e != cudaSuccess) {
            err = std::string("grammar mask upload failed: ") + cuda_text(e);
            return false;
        }
        sp.allow_mask = mask_dev_;
    }
    const int32_t* history_dev = nullptr;
    if (history != nullptr && history_len > 0 && sp.penalty_last_n > 0) {
        const size_t hb = static_cast<size_t>(history_len) * sizeof(int32_t);
        void* hp = history_dev_;
        if (!ensure_lazy(hp, history_cap_, hb, "sampler history", err)) return false;
        history_dev_ = static_cast<int32_t*>(hp);
        const cudaError_t e = cudaMemcpyAsync(history_dev_, history, hb, cudaMemcpyHostToDevice, stream_);
        if (e != cudaSuccess) {
            err = std::string("sampler history upload failed: ") + cuda_text(e);
            return false;
        }
        history_dev = static_cast<const int32_t*>(history_dev_);
    }
    if (sp.ops == nullptr || sp.ops->draw == nullptr) {
        err = "backend sample ops are missing";
        return false;
    }
    backend::SampleArgs sa;
    sa.logits = logits_;
    sa.tokens = pick_;
    sa.rows = 1;
    sa.history = history_dev;
    sa.history_len = history_dev != nullptr ? history_len : 0;
    sa.scratch = backend::Scratch{sample_scratch_, sample_scratch_bytes_};
    sa.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    const backend::Result br = sp.ops->draw(m_.device(), sp, sa);
    if (!br.ok()) {
        err = "sample: " + br.message;
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(stream_);
    if (se != cudaSuccess) {
        err = std::string("sample stream sync failed: ") + cuda_text(se);
        return false;
    }
    int32_t got = -1;
    const cudaError_t ce = cudaMemcpy(&got, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) {
        err = std::string("pick copy failed: ") + cuda_text(ce);
        return false;
    }
    token = got;
    last_pick_ = got;
    return true;
}

model::Result NemotronSession::decode_window(const model::DecodeRequest& r) {
    if (r.tokens == nullptr || r.n_tokens < 1) return err_result("an empty decode window");
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return refused_result("the window runs past the context (" + std::to_string(m_.context()) + ")");
    if (r.tree_accepted != nullptr || r.drawn_drafts)
        return model::Result{model::Status::NotImplemented,
                             "nemotronh: speculative verify/draft windows need a drafter and state snapshot (none in the "
                             "Cascade 3 pack)"};
    const core::OnDevice on(dev_);
    if (r.pos == 0) {
        std::string err;
        if (!reset_state(err)) return err_result(err);
    } else if (state_pos_ != r.pos) {
        return err_result("decode starts at position " + std::to_string(r.pos) + " but the session state is at " +
                          std::to_string(state_pos_) + " (start a new conversation at pos 0)");
    }
    fresh_ = false;
    if (r.sampling != nullptr) {
        last_params_ = *r.sampling;
        have_last_params_ = true;
    } else {
        have_last_params_ = false;
    }
    std::vector<int32_t> picks(static_cast<size_t>(r.n_tokens), -1);
    for (int t = 0; t < r.n_tokens; ++t) {
        const int64_t p = r.pos + t;
        if (p != state_pos_)
            return err_result("decode position " + std::to_string(p) + " is not the state position " +
                              std::to_string(state_pos_));
        std::string err;
        if (!forward_rows(&r.tokens[t], 1, p, false, true, err)) return err_result(err);
        const int32_t* hist = nullptr;
        if (r.history != nullptr && r.history_len > 0)
            hist = r.history + static_cast<size_t>(t) * static_cast<size_t>(r.history_len);
        int32_t tok = -1;
        if (!sample_once(r.sampling, hist, r.history_len, nullptr, nullptr, tok, err)) return err_result(err);
        picks[static_cast<size_t>(t)] = tok;
        last_pick_ = tok;
        state_pos_ = p + 1;
    }
    if (r.row_tokens != nullptr)
        std::copy(picks.begin(), picks.end(), r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = picks.back();
    if (r.logits != nullptr) {
        const cudaError_t e = cudaMemcpy(r.logits, logits_, static_cast<size_t>(g_.n_vocab) * sizeof(float),
                                         cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return err_result(std::string("logits copy failed: ") + cuda_text(e));
    }
    return {};
}

model::Result NemotronSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens < 0 || (r.n_tokens > 0 && r.tokens == nullptr)) return err_result("invalid prompt chunk");
    if (r.n_images > 0 || r.images != nullptr)
        return model::Result{model::Status::NotImplemented, "nemotronh: images are not part of Cascade 3 (text only)"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return refused_result("the prompt runs past the context (" + std::to_string(m_.context()) + ")");
    const core::OnDevice on(dev_);
    if (r.pos == 0) {
        std::string err;
        if (!reset_state(err)) return err_result(err);
    } else if (state_pos_ != r.pos) {
        return err_result("prompt chunk starts at position " + std::to_string(r.pos) +
                          " but the session state is at " + std::to_string(state_pos_) +
                          " (start a new conversation at pos 0)");
    }
    fresh_ = false;
    have_logits_ = false;
    int at = 0;
    while (at < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int n = std::min(kChunkRows, r.n_tokens - at);
        std::string err;
        if (!forward_rows(r.tokens + at, n, r.pos + at, true, false, err)) return err_result(err);
        state_pos_ += n;
        at += n;
        if (r.progress) r.progress(at);
    }
    return {};
}

model::Result NemotronSession::prefill_embeddings(const float*, int, int64_t, model::ImageGrid,
                                                   const model::PrefillCallbacks&) {
    return model::Result{model::Status::NotImplemented, "nemotronh: text-only model (no vision tower in the pack)"};
}

model::Result NemotronSession::set_logit_bias(const float* bias) {
    const core::OnDevice on(dev_);
    if (bias == nullptr) {
        bias_on_ = false;
        return {};
    }
    const size_t bytes = static_cast<size_t>(g_.n_vocab) * sizeof(float);
    std::string err;
    if (!ensure_lazy(bias_dev_, bias_cap_, bytes, "logit bias", err)) return err_result(err);
    const cudaError_t e = cudaMemcpyAsync(bias_dev_, bias, bytes, cudaMemcpyHostToDevice, stream_);
    if (e != cudaSuccess) return err_result(std::string("logit bias upload failed: ") + cuda_text(e));
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return err_result(std::string("logit bias upload sync failed: ") + cuda_text(cudaGetLastError()));
    bias_on_ = true;
    return {};
}

model::Result NemotronSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (row != 0 || !have_logits_)
        return model::Result{model::Status::NotImplemented,
                             "nemotronh: only row 0 of the last one-row decode window can be redrawn"};
    const core::OnDevice on(dev_);
    std::string err;
    int32_t tok = -1;
    if (!sample_once(have_last_params_ ? &last_params_ : nullptr, nullptr, 0, allow_mask, bias, tok, err))
        return err_result(err);
    token = tok;
    return {};
}

model::Result NemotronSession::copy_logits(int row, float* out) {
    if (row != 0 || !have_logits_ || out == nullptr)
        return model::Result{model::Status::NotImplemented, "nemotronh: no logits are held for that row"};
    const core::OnDevice on(dev_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return err_result(std::string("logits sync failed: ") + cuda_text(cudaGetLastError()));
    const cudaError_t e = cudaMemcpy(out, logits_, static_cast<size_t>(g_.n_vocab) * sizeof(float), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return err_result(std::string("logits copy failed: ") + cuda_text(e));
    return {};
}

model::Result NemotronSession::set_history(const int32_t* tokens, int64_t n) {
    history_copy_.assign(tokens, tokens + static_cast<size_t>(std::max<int64_t>(n, 0)));
    return {};
}

model::Result NemotronSession::set_low_memory(bool, int64_t& expert_slots) {
    if (stream_ != nullptr) {
        const core::OnDevice on(dev_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess)
            return err_result(std::string("stream sync failed: ") + cuda_text(cudaGetLastError()));
    }
    expert_slots = 0;
    return {};
}

std::string NemotronSession::info_words() const {
    char buf[256];
    std::snprintf(buf, sizeof buf, "kv=fp16 max_context=%lld mamba_state=%llu expert_tier=host-cpu",
                  (long long) m_.context(), (unsigned long long) mamba_state_bytes_);
    return buf;
}

std::unique_ptr<model::ModelSession> make_session(NemotronModel& model, std::string& err) {
    auto s = std::make_unique<NemotronSession>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::nemotronh
