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
    kernels::iq_embed_rows(30, m.w.embd, static_cast<size_t>(cols) * 2, tok_dev, rows, cols, out, s);
    return backend_cuda_ok("dense backend embed_rows (fallback)", err);
}

inline bool backend_glue_norm(Model& m, const float* x, const float* w, float* out, int rows, int cols, float eps,
                              cudaStream_t s, std::string& err) {
    ModelPlans& plans = *m.backend;
    if (plans.ext != nullptr && plans.ext->rms_norm != nullptr) {
        backend::Result r = plans.ext->rms_norm(*plans.device, x, w, out, rows, cols, eps, backend_stream(s));
        return backend_ok(r, "backend rms_norm", err);
    }
    kernels::rms_norm_rows(x, w, out, rows, cols, eps, s);
    return backend_cuda_ok("dense backend rms_norm (fallback)", err);
}

inline bool backend_glue_add(Model& m, const float* src, float* acc, int64_t count, cudaStream_t s, std::string& err) {
    ModelPlans& plans = *m.backend;
    if (plans.ext != nullptr && plans.ext->add_rows != nullptr) {
        backend::Result r = plans.ext->add_rows(*plans.device, src, acc, count, backend_stream(s));
        return backend_ok(r, "backend add_rows", err);
    }
    kernels::add_scaled(acc, src, nullptr, count, s);
    return backend_cuda_ok("dense backend add_rows (fallback)", err);
}

// ---- KV / scratch views ----------------------------------------------------------------------------------------

inline backend::KvCacheView backend_kv_view(const Model& m, const SessionState& st, int ai) {
    const Geometry& g = m.g;
    backend::KvCacheView kv;
    kv.format = backend::KvFormat::F16;
    kv.k = static_cast<void*>(st.kc[static_cast<size_t>(ai)]);
    kv.v = static_cast<void*>(st.vc[static_cast<size_t>(ai)]);
    kv.capacity = 0;   // dense caches are linear (cell == absolute position)
    kv.cell_stride = static_cast<int64_t>(g.n_kv) * g.head_dim * 2;  // packed fp16 row bytes (pooled: one range per cache)
    kv.cell0 = 0;
    kv.n_kv = g.n_kv;
    kv.head_dim = g.head_dim;
    return kv;
}

inline backend::Scratch backend_attn_scratch_window(Model& m) {
    WindowScratch& b = m.ws;
    const Geometry& g = m.g;
    if (b.qfull == nullptr || b.qo == nullptr) return {};
    const size_t aq = static_cast<size_t>(g.n_head) * g.head_dim;
    const auto* end = static_cast<const uint8_t*>(static_cast<const void*>(b.qo + static_cast<size_t>(m.rows) * aq));
    const auto* base = static_cast<const uint8_t*>(static_cast<const void*>(b.qfull));
    return {b.qfull, end > base ? static_cast<uint64_t>(end - base) : 0};
}

inline backend::Scratch backend_attn_scratch_chunk(Model& m) {
    ChunkScratch& b = m.cs;
    const Geometry& g = m.g;
    if (b.qfull == nullptr || b.qo == nullptr) return {};
    const size_t aq = static_cast<size_t>(g.n_head) * g.head_dim;
    const auto* end = static_cast<const uint8_t*>(static_cast<const void*>(b.qo + static_cast<size_t>(m.chunk) * aq));
    const auto* base = static_cast<const uint8_t*>(static_cast<const void*>(b.qfull));
    return {b.qfull, end > base ? static_cast<uint64_t>(end - base) : 0};
}

inline backend::Scratch backend_ffn_scratch_window(Model& m) {
    WindowScratch& b = m.ws;
    if (b.g == nullptr || b.u == nullptr) return {};
    const size_t n_ff = static_cast<size_t>(m.g.n_ff);
    const auto* end = static_cast<const uint8_t*>(static_cast<const void*>(b.u + static_cast<size_t>(m.rows) * n_ff));
    const auto* base = static_cast<const uint8_t*>(static_cast<const void*>(b.g));
    return {b.g, end > base ? static_cast<uint64_t>(end - base) : 0};
}

inline backend::Scratch backend_ffn_scratch_chunk(Model& m) {
    ChunkScratch& b = m.cs;
    if (b.g == nullptr || b.u == nullptr) return {};
    const size_t n_ff = static_cast<size_t>(m.g.n_ff);
    const auto* end = static_cast<const uint8_t*>(static_cast<const void*>(b.u + static_cast<size_t>(m.chunk) * n_ff));
    const auto* base = static_cast<const uint8_t*>(static_cast<const void*>(b.g));
    return {b.g, end > base ? static_cast<uint64_t>(end - base) : 0};
}

inline uint64_t backend_mixer_bytes(const Geometry& g, uint64_t rows) {
    const auto a256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    const uint64_t c = static_cast<uint64_t>(g.conv_channels());
    const uint64_t vd = static_cast<uint64_t>(g.value_width());
    const uint64_t hv = static_cast<uint64_t>(g.gdn_v_heads);
    return a256(rows * c * 4) + a256(rows * vd * 4) + 2 * a256(rows * hv * 4) + rows * vd * 4;
}

inline backend::Scratch backend_mixer_scratch_window(Model& m) {
    WindowScratch& b = m.ws;
    if (b.mixer_scratch == nullptr) return {};
    return {b.mixer_scratch, backend_mixer_bytes(m.g, static_cast<uint64_t>(m.rows))};
}

inline backend::Scratch backend_mixer_scratch_chunk(Model& m) {
    ChunkScratch& b = m.cs;
    if (b.qkv == nullptr) return {};
    // model.cpp's chunk GDN region (b.qkv..b.y, phase-rewound) is laid out in the T4 mixer scratch order with 256-byte
    // aligned sections; report the bytes it actually spans (for m.chunk rows, the upper bound of any chunk call).
    return {b.qkv, backend_mixer_bytes(m.g, static_cast<uint64_t>(m.chunk))};
}

// ---- stage call helpers ----------------------------------------------------------------------------------------

inline backend::Result call_mixer(Model& m, const LayerPlans& lp, const backend::MixerArgs& args, bool chunk) {
    ModelPlans& plans = *m.backend;
    backend::Device& dev = *plans.device;
    if (plans.ext != nullptr) {
        const dense::backend_ext::GdnArgs gdn{m.g.eps};
        if (chunk && plans.ext->gdn_chunk != nullptr) return plans.ext->gdn_chunk(dev, lp.mixer, args, gdn);
        if (!chunk && plans.ext->gdn_step != nullptr) return plans.ext->gdn_step(dev, lp.mixer, args, gdn);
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
    ModelPlans& plans = *m.backend;
    backend::Device& dev = *plans.device;
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    // Residual buffer: reuse WindowScratch::hl (allocated rows * n_vocab floats; compatibility requires n_vocab >= n_embd
    // and batch windows, which also use hl, are disabled on the migrated path).
    float* resid = reinterpret_cast<float*>(static_cast<void*>(b.hl));
    if (!backend_glue_embed(m, b.tok, T, resid, s, err)) return false;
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
        fa.residual = resid;
        fa.rows = T;
        fa.scratch = backend_ffn_scratch_window(m);
        fa.stream = backend_stream(s);
        if (lp.ffn.ops == nullptr || lp.ffn.ops->decode == nullptr)
            return backend_fail("dense backend: FfnPlan decode callback missing", err);
        if (!backend_ok(lp.ffn.ops->decode(dev, lp.ffn, fa), "dense backend ffn decode", err)) return false;
    }
    if (m.lb > 0) return true;
    // Head: HeadPlan applies the final norm (out_norm, eps) and writes float logits rows [T][n_vocab].
    if (!plans.has_head || plans.head.ops == nullptr || plans.head.ops->logits == nullptr)
        return backend_fail("dense backend: HeadPlan logits callback missing", err);
    backend::HeadArgs ha;
    ha.x = resid;
    ha.logits = st.logits;
    ha.rows = T;
    ha.scratch = backend::Scratch{b.xn, static_cast<uint64_t>(m.rows) * static_cast<uint64_t>(H) * 4};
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
    if (rows != nullptr) {
        if (cudaMemcpyAsync(b.x, rows, static_cast<size_t>(T) * H * sizeof(float), cudaMemcpyHostToDevice, s) !=
            cudaSuccess)
            return backend_cuda_ok("dense backend chunk rows copy", err);
    } else {
        if (cudaMemcpyAsync(b.tok, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s) !=
            cudaSuccess)
            return backend_cuda_ok("dense backend chunk tokens copy", err);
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
