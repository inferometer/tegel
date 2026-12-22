// Minimal independent llama.cpp reference runner: evaluate explicit token ids and
// emit greedy argmax tokens (and optionally full logits rows, f32) from the same ids
// that basalt receives via --tokens. Deterministic, no sampling.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool parse_tokens(const std::string& s, std::vector<llama_token>& out) {
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) ++i;
        if (i >= s.size()) break;
        char* end = nullptr;
        long v = std::strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) return false;
        out.push_back((llama_token) v);
        i = (size_t)(end - s.c_str());
    }
    return !out.empty();
}

static void print_top(const float* lg, int n_vocab, int k, const char* label) {
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        if (lg[a] != lg[b]) return lg[a] > lg[b];
        return a < b;
    });
    std::printf("%s", label);
    for (int i = 0; i < k; ++i) std::printf(" %d:%.6f", idx[i], lg[idx[i]]);
    std::printf("\n");
}

int main(int argc, char** argv) {
    std::string model_path, tok_str, logits_file;
    int max_new = 8;
    uint32_t n_ctx = 1024;
    int threads = 6;
    int ngl = 0;
    bool print_ids_only = false;
    bool tokenize_mode = false;
    bool add_special = false;
    int op_offload = 0;
    std::string text;
    std::vector<llama_token> tokens;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--tokens") tok_str = next();
        else if (a == "--tokenize") { tokenize_mode = true; text = next(); }
        else if (a == "--add-special") add_special = true;
        else if (a == "--op-offload") op_offload = std::atoi(next().c_str());
        else if (a == "--tokens-file") {
            FILE* f = std::fopen(next().c_str(), "r");
            if (!f) { std::fprintf(stderr, "cannot open tokens file\n"); return 2; }
            char buf[4096];
            while (std::fgets(buf, sizeof buf, f)) tok_str += buf;
            std::fclose(f);
        }
        else if (a == "--max-new" || a == "-n") max_new = std::atoi(next().c_str());
        else if (a == "--ctx" || a == "-c") n_ctx = (uint32_t) std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--threads" || a == "-t") threads = std::atoi(next().c_str());
        else if (a == "--ngl") ngl = std::atoi(next().c_str());
        else if (a == "--logits-file") logits_file = next();
        else if (a == "--print-ids") print_ids_only = true;
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s --model MODEL.gguf --tokens \"1,2,3\" [--max-new N] [--ctx N] [--threads N] [--ngl N] [--logits-file F]\n", argv[0]);
            return 0;
        }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || (!tokenize_mode && tok_str.empty())) {
        std::fprintf(stderr, "--model and --tokens (or --tokenize) are required\n");
        return 2;
    }
    if (!tokenize_mode && !parse_tokens(tok_str, tokens)) { std::fprintf(stderr, "bad --tokens\n"); return 2; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    if (tokenize_mode) mp.vocab_only = true;
    const auto t0 = std::chrono::steady_clock::now();
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "llama_model_load_from_file failed: %s\n", model_path.c_str()); llama_backend_free(); return 1; }
    const auto t1 = std::chrono::steady_clock::now();
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (tokenize_mode) {
        std::vector<llama_token> tv((size_t) n_vocab);
        int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), tv.data(), (int32_t) tv.size(), add_special, true);
        if (n < 0) { std::fprintf(stderr, "tokenize failed: %d\n", n); llama_model_free(model); llama_backend_free(); return 1; }
        std::printf("TOKENS");
        for (int32_t i = 0; i < n; ++i) std::printf(" %d", (int) tv[(size_t) i]);
        std::printf("\n");
        llama_model_free(model); llama_backend_free(); return 0;
    }
    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof desc);
    std::printf("REF_MODEL %s\n", desc);
    std::printf("REF_N_VOCAB %d\n", n_vocab);
    std::printf("REF_N_CTX_TRAIN %d\n", llama_model_n_ctx_train(model));
    {
        char b[256] = {0};
        if (llama_model_meta_val_str(model, "general.architecture", b, sizeof b) > 0) std::printf("REF_ARCH %s\n", b);
    }
    std::printf("REF_PROMPT");
    for (llama_token t : tokens) {
        if (t < 0 || t >= n_vocab) { std::fprintf(stderr, "token %d out of vocab %d\n", (int) t, n_vocab); llama_model_free(model); llama_backend_free(); return 2; }
        std::printf(" %d", (int) t);
    }
    std::printf("\n");
    if (print_ids_only) { llama_model_free(model); llama_backend_free(); return 0; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    const uint32_t need = (uint32_t) std::max<int>(512, (int) tokens.size() + max_new + 16);
    cp.n_batch = need;
    cp.n_ubatch = need;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.no_perf = true;
    cp.op_offload = (op_offload != 0); // default: pure CPU host reference (no CUDA op offload)
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "llama_init_from_model failed\n"); llama_model_free(model); llama_backend_free(); return 1; }
    std::printf("REF_CTX %u THREADS %d NGL %d OP_OFFLOAD %d\n", llama_n_ctx(ctx), threads, ngl, op_offload != 0 ? 1 : 0);

    FILE* lf = nullptr;
    if (!logits_file.empty()) {
        lf = std::fopen(logits_file.c_str(), "wb");
        if (!lf) { std::fprintf(stderr, "cannot open logits file %s\n", logits_file.c_str()); return 2; }
        uint32_t hdr[4] = {0x464c4f47u, (uint32_t) n_vocab, 0, 0}; // "GOLF" (logits f32 rows)
        std::fwrite(hdr, sizeof(uint32_t), 4, lf);
    }

    // Prompt batch: logits requested only for the last prompt token.
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == tokens.size()) ? 1 : 0;
    }
    const auto tp0 = std::chrono::steady_clock::now();
    int rc = llama_decode(ctx, batch);
    const auto tp1 = std::chrono::steady_clock::now();
    if (rc != 0) { std::fprintf(stderr, "llama_decode prompt failed: %d\n", rc); llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free(); return 1; }
    std::printf("REF_PREFILL_MS %.1f\n", std::chrono::duration<double, std::milli>(tp1 - tp0).count());

    std::vector<llama_token> produced;
    std::vector<float> logits((size_t) n_vocab);
    int32_t pos = (int32_t) tokens.size();
    for (int step = 0; step < max_new; ++step) {
        float* lg = llama_get_logits_ith(ctx, step == 0 ? -1 : 0);
        if (!lg) { std::fprintf(stderr, "no logits at step %d\n", step); return 1; }
        std::memcpy(logits.data(), lg, sizeof(float) * (size_t) n_vocab);
        if (lf) std::fwrite(logits.data(), sizeof(float), (size_t) n_vocab, lf);
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > logits[best] || (std::isnan(logits[best]) && !std::isnan(logits[i]))) best = i;
        }
        if (step == 0) {
            print_top(logits.data(), n_vocab, 5, "REF_TOP5 0");
            std::printf("REF_ARGMAX 0 %d\n", best);
        } else if (step < 4) {
            print_top(logits.data(), n_vocab, 5, ("REF_TOP5 " + std::to_string(step)).c_str());
            std::printf("REF_ARGMAX %d %d\n", step, best);
        }
        produced.push_back((llama_token) best);
        std::printf("REF_TOK %d %d\n", step, best);
        std::fflush(stdout);
        if (step + 1 == max_new) break;
        // decode the just-chosen token to obtain the next row's logits
        batch.n_tokens = 1;
        batch.token[0] = (llama_token) best;
        batch.pos[0] = (llama_pos) pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        rc = llama_decode(ctx, batch);
        if (rc != 0) { std::fprintf(stderr, "llama_decode step %d failed: %d\n", step, rc); return 1; }
    }
    const auto t2 = std::chrono::steady_clock::now();
    std::printf("REF_GENERATED");
    for (llama_token t : produced) std::printf(" %d", (int) t);
    std::printf("\n");
    std::printf("REF_TIMES load_ms %.0f decode_call_ms %.1f\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - tp1).count());
    if (lf) std::fclose(lf);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
