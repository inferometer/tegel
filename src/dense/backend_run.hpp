// src/dense/backend_run.hpp - runtime dispatch of the dense stack's decode window / prompt chunk / head / sample
// through the T0 backend stage ops prepared in backend_plan.hpp (Inferrum T5).
//
// The migrated path runs the dense stack's residual stream in FP32 (upstream uses BF16 residual rows in decode
// windows and prompt chunks): each block pre-norms the residual through the glue adapter, calls the prepared
// Attention/Mixer stage op (fp16 KV cache, pre-normed input), adds the residual, then pre-norms and calls the
// Ffn stage op (which adds the residual itself), and finally HeadOps on the logits.  No direct upstream dense stage
// kernel (wgemm/mmq/gqa/gdn/moe/head) is called here; the only upstream kernels kept behind the glue adapter are the
// shared RMSNorm/add/embedding helpers until the backend extension provides them (see backend_ext.hpp).
#pragma once

#include "internal.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::dense::backend_detail {

inline backend::Stream backend_stream(cudaStream_t s) { return backend::Stream::from_native(static_cast<void*>(s)); }

inline bool backend_cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

inline bool backend_ok(const backend::Result& r, const char* what, std::string& err) {
    if (r.ok()) return true;
    err = std::string(what) + ": " + r.message;
    return false;
}

inline bool backend_fail(std::string msg, std::string& err) {
    err = std::move(msg);
    return false;
}

// ---- glue adapter (extension op when present, shared upstream kernels as transitional fallback) -----------------

inline bool backend_glue_embed(Model& m, const int32_t* tok_dev, int rows, float* out, cudaStream_t s, std::string& err) {
    ModelPlans& plans = *m.backend;
    const int cols = m.g.n_embd;
    if (plans.ext != nullptr && plans.ext->embed_rows != nullptr) {
        backend::Result r =
            plans.ext->embed_rows(*plans.device, tok_dev, m.w.embd, rows, cols, out, backend_stream(s));
        return backend_ok(r, "backend embed_rows", err);
    }
#if defined(BASALT_INFERRUM_OLDGPU)
    return backend_fail("dense backend: extension embed_rows is missing; the upstream dense glue kernel fallback "
                        "has no old-GPU profile cubins", err);
#else
    kernels::iq_embed_rows(30, m.w.embd, static_cast<size_t>(cols) * 2, tok_dev, rows, cols, out, s);
    return backend_cuda_ok("dense backend embed_rows (fallback)", err);
#endif
}

inline bool backend_glue_norm(Model& m, const float* x, const float* w, float* out, int rows, int cols, float eps,
                              cudaStream_t s, std::string& err) {
    // Upstream qwen35 norm weights (attn_norm, post_attention_norm, q/k norm, GDN gamma, out_norm) are used directly
    // (no +1 offset): the dense kernels multiply x * rsqrt(mean+eps) * w (dense_ops_attn_prep.cuh:82 and the GDN
    // norm/gating kernels), and converter/GGUF offsets are already folded.  Glue ops keep the documented per-op
    // upstream fallback (they carry no recurrent state).
    ModelPlans& plans = *m.backend;
    if (plans.ext != nullptr && plans.ext->rms_norm != nullptr) {
        backend::Result r = plans.ext->rms_norm(*plans.device, x, w, out, rows, cols, eps, backend_stream(s));
        return backend_ok(r, "backend rms_norm", err);
    }
#if defined(BASALT_INFERRUM_OLDGPU)
    return backend_fail("dense backend: extension rms_norm is missing; the upstream dense glue kernel fallback "
                        "has no old-GPU profile cubins", err);
#else
    kernels::rms_norm_rows(x, w, out, rows, cols, eps, s);
    return backend_cuda_ok("dense backend rms_norm (fallback)", err);
#endif
}

inline bool backend_glue_add(Model& m, const float* src, float* acc, int64_t count, cudaStream_t s, std::string& err) {
    ModelPlans& plans = *m.backend;
    if (plans.ext != nullptr && plans.ext->add_rows != nullptr) {
        backend::Result r = plans.ext->add_rows(*plans.device, src, acc, count, backend_stream(s));
        return backend_ok(r, "backend add_rows", err);
    }
#if defined(BASALT_INFERRUM_OLDGPU)
    return backend_fail("dense backend: extension add_rows is missing; the upstream dense glue kernel fallback "
                        "has no old-GPU profile cubins", err);
#else
    // Upstream add_scaled with a null scale is a plain acc += src (dense_ops_rows.cuh add_scaled_kernel).
    kernels::add_scaled(acc, src, nullptr, count, s);
    return backend_cuda_ok("dense backend add_rows (fallback)", err);
#endif
}

// ---- KV / scratch views ----------------------------------------------------------------------------------------

inline backend::KvCacheView backend_kv_view(const Model& m, const SessionState& st, int ai) {
    const Geometry& g = m.g;
    backend::KvCacheView kv;
    // Compatibility refuses quantized KV on the migrated path, so the dense path only exposes fp16 caches here.
    // T4 attention's INT8 support uses fp16 scales per 64 values; upstream dense int8 uses per-32 scales/NVFP4/K8V5
    // packed buffers, which is not wired through this view.
    kv.format = backend::KvFormat::F16;
    kv.k = static_cast<void*>(st.kc[static_cast<size_t>(ai)]);
    kv.v = static_cast<void*>(st.vc[static_cast<size_t>(ai)]);
    kv.capacity = 0;   // dense caches are linear (cell == absolute position)
    kv.cell_stride = static_cast<int64_t>(g.n_kv) * g.head_dim * 2;  // packed fp16 row bytes (pooled: one range per cache)
    kv.cell0 = 0;
    kv.n_kv = g.n_kv;
    kv.head_dim = g.head_dim;
    // Positions come from args.pos_dev = b.iota, which forward.cpp refreshes with absolute positions on every window
    // launch (including before a captured graph replay); cell0 stays 0 and the kernel addresses cell = pos_dev[row].
    return kv;
}

inline backend::Scratch backend_attn_scratch_window(Model& m) {
    WindowScratch& b = m.ws;
    if (b.qfull == nullptr || b.k == nullptr || b.v == nullptr || b.qo == nullptr) return {};
    // Span computed from geometry; model.cpp checked the qfull|k|v|qo members are contiguous in this order.
    return {b.qfull, plan_attention_scratch_bytes(m.g, m.rows)};
}

inline backend::Scratch backend_attn_scratch_chunk(Model& m) {
    ChunkScratch& b = m.cs;
    if (b.qfull == nullptr || b.k == nullptr || b.v == nullptr || b.qo == nullptr) return {};
    // Span computed from geometry; ensure_chunk checked the qfull|k|v|qo members are contiguous in this order.
    return {b.qfull, plan_attention_scratch_bytes(m.g, m.chunk)};
}

inline backend::Scratch backend_ffn_scratch_window(Model& m) {
    WindowScratch& b = m.ws;
    if (b.g == nullptr || b.u == nullptr) return {};
    // Span computed from geometry; model.cpp checked g|u are contiguous in this order.
    return {b.g, plan_ffn_scratch_bytes(m.g, m.rows)};
}

inline backend::Scratch backend_ffn_scratch_chunk(Model& m) {
    ChunkScratch& b = m.cs;
    if (b.g == nullptr || b.u == nullptr) return {};
    // Span computed from geometry; ensure_chunk checked g|u are contiguous in this order.
    return {b.g, plan_ffn_scratch_bytes(m.g, m.chunk)};
}

inline uint64_t backend_mixer_bytes(const Geometry& g, uint64_t rows) {
    return plan_mixer_scratch_bytes(g, rows);
}

inline backend::Scratch backend_mixer_scratch_window(Model& m) {
    WindowScratch& b = m.ws;
    if (b.mixer_scratch == nullptr) return {};
    return {b.mixer_scratch, backend_mixer_bytes(m.g, static_cast<uint64_t>(m.rows))};
}

inline backend::Scratch backend_mixer_scratch_chunk(Model& m) {
    ChunkScratch& b = m.cs;
    if (b.qkv == nullptr) return {};
    // ensure_chunk checked model.cpp's chunk GDN region (b.qkv..b.y, phase-rewound) is contiguous in T4 scratch order
    // with 256-byte aligned section starts; the span size is computed from geometry for m.chunk rows.
    return {b.qkv, backend_mixer_bytes(m.g, static_cast<uint64_t>(m.chunk))};
}

// ---- stage call helpers ----------------------------------------------------------------------------------------

inline backend::Result call_mixer(Model& m, const LayerPlans& lp, const backend::MixerArgs& args, bool chunk) {
    ModelPlans& plans = *m.backend;
    backend::Device& dev = *plans.device;
    if (lp.mixer.shape.kind == backend::MixerKind::Gdn && !plans.ext_gdn &&
        (lp.mixer.flags & dense::backend_ext::kMixerFlagGdnConventionMask) != 0)
        return backend::refused("dense backend: GDN plan carries model convention flags without plan-level extension "
                                "dispatch; refusing generic T4 mixer with mismatched conventions");
    // One plan-wide decision covers both step and chunk.  A partial extension is refused at plan build time, so this
    // path never mixes an extension callback with the generic MixerOps implementation (different state layouts).
    if (plans.ext_gdn) {
        if (plans.ext == nullptr || plans.ext->gdn_step == nullptr || plans.ext->gdn_chunk == nullptr)
            return backend::error("dense backend: inconsistent GDN extension plan (all-or-nothing dispatch violated)");
        // Runtime guard for the upstream-layout GDN state: a zero state_bytes must never skip the size check (the
        // extension repeats this check; the planner also validates the recorded value against geometry).
        const int64_t want_state = extension_gdn_state_bytes(m.g);
        if (want_state <= 0 || lp.mixer.state_bytes <= 0 || lp.mixer.state_bytes != want_state)
            return backend::error("dense backend: GDN MixerPlan.state_bytes must be nonzero and equal the upstream GDN "
                                  "state size (" + std::to_string(want_state) + " bytes, got " +
                                  std::to_string(lp.mixer.state_bytes) + ")");
        const dense::backend_ext::GdnArgs gdn{m.g.eps};
        return chunk ? plans.ext->gdn_chunk(dev, lp.mixer, args, gdn)
                     : plans.ext->gdn_step(dev, lp.mixer, args, gdn);
    }
    if (lp.mixer.ops == nullptr) return backend::not_implemented("dense backend: MixerPlan has no ops pointer");
    if (chunk) {
        if (lp.mixer.ops->chunk == nullptr) return backend::not_implemented("dense backend: MixerOps::chunk null");
        return lp.mixer.ops->chunk(dev, lp.mixer, args);
    }
    if (lp.mixer.ops->step == nullptr) return backend::not_implemented("dense backend: MixerOps::step null");
    return lp.mixer.ops->step(dev, lp.mixer, args);
}

// ---- decode window body ----------------------------------------------------------------------------------------

inline bool backend_window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree,
                                std::string& err) {
    if (tree != nullptr) return backend_fail("dense backend: tree verify windows are not migrated", err);
    if (m.backend == nullptr || m.ws.hl == nullptr) return backend_fail("dense backend: model has no backend plan", err);
    if (m.rows <= 0 || T <= 0 || T > m.rows)
        return backend_fail("dense backend: window rows " + std::to_string(T) + " outside the prepared window workspace (" +
                                std::to_string(m.rows) + ")", err);
    ModelPlans& plans = *m.backend;
    backend::Device& dev = *plans.device;
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    // Residual buffer: reuse WindowScratch::hl (allocated rows * n_vocab floats; compatibility requires n_vocab >= n_embd
    // and batch windows, which also use hl, are disabled on the migrated path).
    float* resid = reinterpret_cast<float*>(static_cast<void*>(b.hl));
    const SplitHand* hand = m.hand;
    const bool split = hand != nullptr;
    const auto op_ok = [&](const backend::Result& r, const char* what) -> bool { return backend_ok(r, what, err); };
    if (m.lb > 0) {
        // A later card of a layer split: wait for the residual from the previous card and load its FP32 rows.
        if (!split) return backend_fail("dense backend: a later card has no split hand-off", err);
        if (hand->fwd32 == nullptr)
            return backend_fail("dense backend: split hand-off has no FP32 forward buffer", err);
        if (plans.ext == nullptr || plans.ext->wait_flag == nullptr || plans.ext->load_mapped == nullptr)
            return backend_fail("dense backend: extension lacks cross-card hand-off ops", err);
        if (!op_ok(plans.ext->wait_flag(dev, hand->flag, 1, backend_stream(s)), "split wait fwd")) return false;
        if (!op_ok(plans.ext->load_mapped(dev, resid, hand->fwd32, static_cast<int64_t>(T) * H, backend_stream(s)),
                   "split load fwd"))
            return false;
    } else {
        if (!backend_glue_embed(m, b.tok, T, resid, s, err)) return false;
    }
    for (int il = m.lb; il < m.le; ++il) {
        const LayerPlans& lp = plans.layers[static_cast<size_t>(il)];
        const Layer& L = m.w.layers[static_cast<size_t>(il)];
        if (L.kind == Mixer::Gdn) {
            if (!lp.has_mixer) return backend_fail("dense backend: layer " + std::to_string(il) + " has no mixer plan", err);
            const int gi = m.gdn_index[static_cast<size_t>(il)];
            if (gi < 0) return backend_fail("dense backend: layer has no GDN index", err);
            if (!backend_glue_norm(m, resid, lp.attn_norm, b.xn, T, H, g.eps, s, err)) return false;
            backend::MixerArgs args;
            args.x = b.xn;
            args.out = b.tmp;
            args.rows = T;
            args.pos0 = pos;
            args.state = st.gdn + static_cast<size_t>(gi) * st.gdn_floats;
            args.scratch = backend_mixer_scratch_window(m);
            args.stream = backend_stream(s);
            if (!backend_ok(call_mixer(m, lp, args, /*chunk=*/false), "dense backend mixer step", err)) return false;
            if (!backend_glue_add(m, b.tmp, resid, static_cast<int64_t>(T) * H, s, err)) return false;
        } else {
            if (!lp.has_attention)
                return backend_fail("dense backend: layer " + std::to_string(il) + " has no attention plan", err);
            const int ai = m.attn_index[static_cast<size_t>(il)];
            if (ai < 0) return backend_fail("dense backend: layer has no attention index", err);
            if (!backend_glue_norm(m, resid, lp.attn_norm, b.xn, T, H, g.eps, s, err)) return false;
            backend::AttentionDecodeArgs args;
            args.x = b.xn;
            args.out = b.tmp;
            args.rows = T;
            args.pos0 = pos;
            args.pos_dev = b.iota;   // uploaded per launch (captured graphs read device positions)
            args.kv = backend_kv_view(m, st, ai);
            args.tree_mask = nullptr;
            args.scratch = backend_attn_scratch_window(m);
            args.stream = backend_stream(s);
            if (lp.attention.ops == nullptr || lp.attention.ops->decode == nullptr)
                return backend_fail("dense backend: AttentionPlan decode callback missing", err);
            if (!backend_ok(lp.attention.ops->decode(dev, lp.attention, args), "dense backend attention decode", err))
                return false;
            if (!backend_glue_add(m, b.tmp, resid, static_cast<int64_t>(T) * H, s, err)) return false;
        }
        if (!lp.has_ffn) return backend_fail("dense backend: layer " + std::to_string(il) + " has no ffn plan", err);
        if (!backend_glue_norm(m, resid, lp.ffn_norm, b.xn, T, H, g.eps, s, err)) return false;
        backend::FfnDecodeArgs fa;
        fa.x = b.xn;
        fa.out = resid;
        // The T4 FFN writes each element after reading its alias: out/residual may alias x/residual elementwise.
        fa.residual = resid;
        fa.rows = T;
        fa.scratch = backend_ffn_scratch_window(m);
        fa.stream = backend_stream(s);
        if (lp.ffn.ops == nullptr || lp.ffn.ops->decode == nullptr)
            return backend_fail("dense backend: FfnPlan decode callback missing", err);
        if (!backend_ok(lp.ffn.ops->decode(dev, lp.ffn, fa), "dense backend ffn decode", err)) return false;
    }
    if (m.lb > 0) {
        if (split) {
            const int64_t count = static_cast<int64_t>(T) * H;
            if (m.split) {   // a middle card: hand to the next card and take its rows back
                if (m.split_model == nullptr || m.split_model->hand == nullptr ||
                    plans.ext == nullptr || plans.ext->store_mapped == nullptr || plans.ext->signal_flag == nullptr ||
                    plans.ext->wait_flag == nullptr || plans.ext->load_mapped == nullptr)
                    return backend_fail("dense backend: chain split hand-off is not configured", err);
                SplitHand* down = m.split_model->hand;
                if (down->fwd32 == nullptr || down->ret32 == nullptr)
                    return backend_fail("dense backend: chain split hand-off has no FP32 buffers", err);
                if (!op_ok(plans.ext->store_mapped(dev, down->fwd32, resid, count, backend_stream(s)), "split store fwd"))
                    return false;
                if (!op_ok(plans.ext->signal_flag(dev, down->flag, 1, backend_stream(s)), "split signal fwd")) return false;
                if (!op_ok(plans.ext->wait_flag(dev, down->flag + 1, 1, backend_stream(s)), "split wait ret")) return false;
                if (!op_ok(plans.ext->load_mapped(dev, resid, down->ret32, count, backend_stream(s)), "split load ret"))
                    return false;
            }
            if (hand->ret32 == nullptr)
                return backend_fail("dense backend: split hand-off has no FP32 return buffer", err);
            if (plans.ext == nullptr || plans.ext->store_mapped == nullptr || plans.ext->signal_flag == nullptr)
                return backend_fail("dense backend: extension lacks cross-card hand-off ops", err);
            if (!op_ok(plans.ext->store_mapped(dev, hand->ret32, resid, count, backend_stream(s)), "split store ret"))
                return false;
            if (!op_ok(plans.ext->signal_flag(dev, hand->flag + 1, 1, backend_stream(s)), "split signal ret"))
                return false;
        }
        return true;
    }
    if (split) {
        const int64_t count = static_cast<int64_t>(T) * H;
        if (m.hand->fwd32 == nullptr || m.hand->ret32 == nullptr)
            return backend_fail("dense backend: split hand-off has no FP32 buffers", err);
        if (plans.ext == nullptr || plans.ext->store_mapped == nullptr || plans.ext->signal_flag == nullptr ||
            plans.ext->wait_flag == nullptr || plans.ext->load_mapped == nullptr)
            return backend_fail("dense backend: extension lacks cross-card hand-off ops", err);
        if (!op_ok(plans.ext->store_mapped(dev, m.hand->fwd32, resid, count, backend_stream(s)), "split store fwd"))
            return false;
        if (!op_ok(plans.ext->signal_flag(dev, m.hand->flag, 1, backend_stream(s)), "split signal fwd")) return false;
        if (!op_ok(plans.ext->wait_flag(dev, m.hand->flag + 1, 1, backend_stream(s)), "split wait ret")) return false;
        if (!op_ok(plans.ext->load_mapped(dev, resid, m.hand->ret32, count, backend_stream(s)), "split load ret"))
            return false;
    }
    // Head: HeadPlan applies the final norm (out_norm, eps) and writes float logits rows [T][n_vocab].
    if (!plans.has_head || plans.head.ops == nullptr || plans.head.ops->logits == nullptr)
        return backend_fail("dense backend: HeadPlan logits callback missing", err);
    backend::HeadArgs ha;
    ha.x = resid;
    ha.logits = st.logits;
    ha.rows = T;
    ha.scratch = backend::Scratch{b.xn, plan_head_scratch_bytes(g, m.rows)};
    ha.stream = backend_stream(s);
    if (!backend_ok(plans.head.ops->logits(dev, plans.head, ha), "dense backend head logits", err)) return false;
    return true;
}

// ---- prompt chunk body -----------------------------------------------------------------------------------------

inline bool backend_chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, bool last_read,
                                 std::string& err) {
    ModelPlans& plans = *m.backend;
    backend::Device& dev = *plans.device;
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    float* resid = b.x;
    for (int il = l0; il < l1; ++il) {
        const LayerPlans& lp = plans.layers[static_cast<size_t>(il)];
        const Layer& L = m.w.layers[static_cast<size_t>(il)];
        const bool unread = il == g.n_layers - 1 && !last_read;
        if (L.kind == Mixer::Gdn) {
            if (!lp.has_mixer) return backend_fail("dense backend: layer " + std::to_string(il) + " has no mixer plan", err);
            const int gi = m.gdn_index[static_cast<size_t>(il)];
            if (gi < 0) return backend_fail("dense backend: layer has no GDN index", err);
            if (!backend_glue_norm(m, resid, lp.attn_norm, b.xn, T, H, g.eps, s, err)) return false;
            backend::MixerArgs args;
            args.x = b.xn;
            args.out = b.tmp;
            args.rows = T;
            args.pos0 = pos;
            args.state = st.gdn + static_cast<size_t>(gi) * st.gdn_floats;
            args.scratch = backend_mixer_scratch_chunk(m);
            args.stream = backend_stream(s);
            if (!backend_ok(call_mixer(m, lp, args, /*chunk=*/true), "dense backend mixer chunk", err)) return false;
            if (!backend_glue_add(m, b.tmp, resid, static_cast<int64_t>(T) * H, s, err)) return false;
        } else {
            if (!lp.has_attention)
                return backend_fail("dense backend: layer " + std::to_string(il) + " has no attention plan", err);
            const int ai = m.attn_index[static_cast<size_t>(il)];
            if (ai < 0) return backend_fail("dense backend: layer has no attention index", err);
            if (!backend_glue_norm(m, resid, lp.attn_norm, b.xn, T, H, g.eps, s, err)) return false;
            backend::AttentionPromptArgs args;
            args.x = b.xn;
            args.out = b.tmp;
            args.rows = T;
            args.pos0 = pos;
            args.kv = backend_kv_view(m, st, ai);
            args.scratch = backend_attn_scratch_chunk(m);
            args.stream = backend_stream(s);
            if (lp.attention.ops == nullptr || lp.attention.ops->prompt == nullptr)
                return backend_fail("dense backend: AttentionPlan prompt callback missing", err);
            if (!backend_ok(lp.attention.ops->prompt(dev, lp.attention, args), "dense backend attention prompt", err))
                return false;
            if (!backend_glue_add(m, b.tmp, resid, static_cast<int64_t>(T) * H, s, err)) return false;
        }
        if (unread) break;
        if (!lp.has_ffn) return backend_fail("dense backend: layer " + std::to_string(il) + " has no ffn plan", err);
        if (!backend_glue_norm(m, resid, lp.ffn_norm, b.xn, T, H, g.eps, s, err)) return false;
        backend::FfnPromptArgs fa;
        fa.x = b.xn;
        fa.out = resid;
        fa.residual = resid;
        fa.rows = T;
        fa.pos0 = pos;
        fa.scratch = backend_ffn_scratch_chunk(m);
        fa.stream = backend_stream(s);
        if (lp.ffn.ops == nullptr || lp.ffn.ops->prompt == nullptr)
            return backend_fail("dense backend: FfnPlan prompt callback missing", err);
        if (!backend_ok(lp.ffn.ops->prompt(dev, lp.ffn, fa), "dense backend ffn prompt", err)) return false;
    }
    return true;
}

inline bool backend_forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T,
                                  int64_t pos, const int32_t* pos3, std::string& err) {
    if (!m.ensure_chunk(err)) return false;
    if (T <= 0 || T > m.chunk)
        return backend_fail("dense backend: prompt chunk rows exceed the prepared chunk workspace", err);
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    if (tokens == nullptr && rows == nullptr) return backend_fail("dense backend: chunk has no input rows", err);
    // Text-only positions: every row's three M-RoPE coordinates must coincide (the plain T4 attention prompt uses
    // pos0 + row; image grids with distinct (t,h,w) coordinates are refused by compatibility anyway).
    if (pos3 != nullptr) {
        for (int t = 0; t < T; ++t) {
            const int32_t* p = pos3 + static_cast<size_t>(t) * 3;
            if (!(p[0] == p[1] && p[1] == p[2])) {
                return backend_fail("dense backend: mixed M-RoPE positions (images) are not migrated", err);
            }
            if (t > 0 && p[0] != pos + t) {
                return backend_fail("dense backend: non-contiguous prompt positions are not migrated", err);
            }
        }
    }
    // `rows` is the upstream forward_chunk float row API (already FP32 even when upstream decodes in BF16); copying it
    // as FP32 matches the non-migrated chunk entry point.
    if (rows != nullptr) {
        const cudaError_t copy = cudaMemcpyAsync(b.x, rows, static_cast<size_t>(T) * H * sizeof(float),
                                                 cudaMemcpyHostToDevice, s);
        if (copy != cudaSuccess) {
            err = std::string("dense backend chunk rows copy: ") + cudaGetErrorString(copy);
            return false;
        }
    } else {
        const cudaError_t copy = cudaMemcpyAsync(b.tok, tokens, static_cast<size_t>(T) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, s);
        if (copy != cudaSuccess) {
            err = std::string("dense backend chunk tokens copy: ") + cudaGetErrorString(copy);
            return false;
        }
        if (!backend_glue_embed(m, b.tok, T, b.x, s, err)) return false;
    }
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    const bool read_last = st.mtp_kc != nullptr ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(), m.g.n_layers - 1) !=
                                        taps->target_layers.end());
    if (!backend_chunk_layers(m, st, T, pos, 0, m.g.n_layers, read_last, err)) return false;
    return backend_cuda_ok("dense backend chunk", err);
}

}  // namespace basalt::dense::backend_detail
