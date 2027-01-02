// tests/models/qwen35/oldgpu_moe_test.cpp - the old cards' runtime of the routed-expert variant (qwen35moe) on tiny synthetic
// packs (tools/convert/make_tiny_qwen35moe_packs.py DIR; the folder is the argument, which the build makes and ctest passes,
// or BASALT_TINY_QWEN35MOE). No real model.
//
//   same against dense   a layer whose experts are all the dense model's MLP, with a shared expert that adds next to nothing,
//                        gives the dense model's logits: prompt rows and written tokens, also past the first K/V step, where
//                        the routed variant's K/V has grown and the dense model's was whole from the start
//   moe                  different experts: a short prompt has the same bits in one call, in pieces and as written tokens; a
//                        long prompt the same bits in two reads; with almost no room for experts on the card (most computed
//                        on the CPU or sent up) the same bits as with all of them there, short and long
//                        the same with a card that holds part of the experts and reads 1,024 or 2,048 tokens at a time:
//                        once with the long chunks' buffers in memory of their own, once in experts' places (when a load
//                        lends places; else the output says that this was not tested)
//   auto rule            what --gpu-mode auto asks of a card (Stage::holds_all): the experts' bytes in the pack are not room
//                        enough for their places, the places' bytes and what the tier keeps free are, to the byte
//   drafter              the next-token layer drafts through its own experts; windows of drafts, right ones and wrong ones,
//                        write the tokens plain decoding writes
//
// One card. Exits 77 without a card or the packs.
#include "basalt/core/device.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/meta.hpp"
#include "models/qwen35/oldgpu/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

using Rows = std::vector<std::vector<float>>;

struct Run {
    models::qwen35::oldgpu::Model m;
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    std::string err;

    /// `reserve_mib`: what the card keeps free beyond the model (below 0: the model's own).
    bool open(const std::string& pack, int spec, int reserve_mib = -1, int64_t context = 8192, int slots = 1) {
        core::ModelFile file;   // as the program does before it asks a model for a pack: its tensors as a GGUF's
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) return false;
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = context;
        req.spec = spec, req.draft = spec > 1;
        req.sessions = slots;
        req.gpus.cards.resize(1);
        if (reserve_mib >= 0) req.vram_reserve_given = true, req.vram_reserve_mib = reserve_mib;
        core::LoadPlan reads;
        model::Result r = m.plan(req, reads, sessions);
        if (r.ok()) r = m.attach(req, sessions);
        err = r.message;
        return r.ok() && static_cast<int>(sessions.size()) == slots;
    }
    model::ModelSession& s(int slot = 0) { return *sessions[static_cast<size_t>(slot)]; }
    /// The tokens of a prompt it reads at a time.
    int chunk() {
        const std::string words = s().info_words();
        const size_t at = words.find("chunk=");
        return at == std::string::npos ? 0 : std::atoi(words.c_str() + at + 6);
    }

    /// Reads tokens [from, from + n) of `t`, a part of a piece of `piece` tokens; the logits after each row to `rows`.
    bool read(const std::vector<int32_t>& t, int from, int n, int piece, Rows* rows) {
        model::PrefillRequest r;
        r.tokens = t.data() + from, r.n_tokens = n, r.pos = from, r.piece_tokens = piece, r.total_tokens = n;
        if (rows != nullptr) r.row_logits = [&](int, std::vector<float>&& l) { return rows->push_back(std::move(l)), true; };
        const model::Result got = s().prefill_chunk(r);
        err = got.message;
        return got.ok();
    }
    bool read_slot(int slot, const std::vector<int32_t>& t, int from, int n, int piece, Rows* rows) {
        model::PrefillRequest r;
        r.tokens = t.data() + from, r.n_tokens = n, r.pos = from, r.piece_tokens = piece, r.total_tokens = n;
        if (rows != nullptr) r.row_logits = [&](int, std::vector<float>&& l) { return rows->push_back(std::move(l)), true; };
        const model::Result got = s(slot).prefill_chunk(r);
        err = got.message;
        return got.ok();
    }
    /// A window of `n` tokens from `pos`: the pick after each row, and the logits after the last.
    bool step(const int32_t* tokens, int n, int64_t pos, int32_t* picks, std::vector<float>* logits) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.row_tokens = picks;
        if (logits != nullptr) logits->assign(static_cast<size_t>(m.desc().n_vocab), 0.0f), r.logits = logits->data();
        const model::Result got = s().decode_window(r);
        err = got.message;
        return got.ok();
    }
};

std::vector<int32_t> text(int n, uint32_t seed) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int32_t& x : t) seed = seed * 1664525u + 1013904223u, x = static_cast<int32_t>(seed >> 24);   // the byte tokens
    return t;
}

/// The largest difference of two rows of logits over the root mean square of the first.
double apart(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return INFINITY;
    double most = 0, sum = 0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i])), sum += static_cast<double>(a[i]) * a[i];
    return std::isfinite(most) && sum > 0 ? most / std::sqrt(sum / static_cast<double>(a.size())) : INFINITY;
}
double apart(const Rows& a, const Rows& b) {
    if (a.size() != b.size() || a.empty()) return INFINITY;
    double most = 0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, apart(a[i], b[i]));
    return most;
}
int32_t top(const std::vector<float>& l) { return static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin()); }
std::string num(double x) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2g", x);
    return t;
}

/// A short prompt read at once, then `steps` written tokens of `t` behind it: the rows' logits.
bool short_text(Run& r, const std::vector<int32_t>& t, int prompt, int steps, Rows& rows) {
    rows.clear();
    if (!r.read(t, 0, prompt, prompt, &rows)) return false;
    for (int i = 0; i < steps; ++i) {
        std::vector<float> l;
        int32_t pick = 0;
        if (!r.step(&t[static_cast<size_t>(prompt + i)], 1, prompt + i, &pick, &l)) return false;
        rows.push_back(std::move(l));
    }
    return true;
}

void same_as_dense(const std::string& dir) {
    Run dense, same;
    if (!dense.open(dir + "/dense.basalt", 0)) return check(false, "the dense pack loads: " + dense.err);
    if (!same.open(dir + "/same.basalt", 0)) return check(false, "the pack with equal experts loads: " + same.err);
    const std::vector<int32_t> t = text(2200, 7);
    Rows a, b;
    const bool ran = short_text(dense, t, 40, 8, a) && short_text(same, t, 40, 8, b);
    check(ran, "both read 40 tokens and write 8" + (ran ? std::string() : ": " + dense.err + same.err));
    if (!ran) return;
    const double d = apart(a, b);
    check(d < 1e-4, "equal experts and an empty shared expert give the dense model's logits, 48 rows, off by " + num(d) + " of their size");
    // token by token past the first K/V step: every cell the grown K/V holds is read by the rows behind it
    const int from = 48, to = 2140;
    std::vector<float> la, lb;
    bool ok = true;
    double worst = 0;
    for (int i = from; ok && i < to; ++i) {
        int32_t pa = 0, pb = 0;
        const bool last = i + 1 == to || i % 97 == 0;
        ok = dense.step(&t[static_cast<size_t>(i)], 1, i, &pa, last ? &la : nullptr) && same.step(&t[static_cast<size_t>(i)], 1, i, &pb, last ? &lb : nullptr);
        if (ok && last) worst = std::max(worst, apart(la, lb));
    }
    check(ok, "both write on to position " + std::to_string(to) + (ok ? std::string() : ": " + dense.err + same.err));
    if (ok) check(worst < 1e-3, "with a K/V that grew past 2,048 positions the logits stay the dense model's, off by " + num(worst));
}

void pieces_and_places(const std::string& dir) {
    const std::string pack = dir + "/moe.basalt";
    const std::vector<int32_t> t = text(6400, 11);
    Run all;
    if (!all.open(pack, 0)) return check(false, "the pack with different experts loads: " + all.err);
    check(all.s().off_card_expert_share() == 0.0, "every expert of the tiny pack has a place on the card");
    Rows whole, parts, written, twice;
    bool ok = short_text(all, t, 40, 8, whole);
    check(ok, "40 tokens read, 8 written" + (ok ? std::string() : ": " + all.err));
    if (!ok) return;
    bool finite = true;
    for (const auto& row : whole)
        for (const float x : row) finite = finite && std::isfinite(x);
    check(finite, "the logits are finite");
    // the same prompt in pieces of 7 and 33, and as written tokens
    ok = all.read(t, 0, 7, 40, &parts) && all.read(t, 7, 33, 40, &parts);
    check(ok && std::equal(parts.begin(), parts.end(), whole.begin()), "a short prompt read in parts of 7 and 33 tokens has the same bits");
    {
        Run one;
        ok = one.open(pack, 0);
        for (int i = 0; ok && i < 48; ++i) {
            std::vector<float> l;
            int32_t pick = 0;
            ok = one.step(&t[static_cast<size_t>(i)], 1, i, &pick, &l);
            written.push_back(std::move(l));
        }
        check(ok && written == whole, "the 48 tokens written one by one have the same bits as the prompt's rows" + (ok ? std::string() : ": " + one.err));
        if (ok && written != whole) std::printf("     off by %s of their size\n", num(apart(written, whole)).c_str());
    }
    // a long prompt: rounded products, several chunks, the K/V grown before its first
    Rows long_rows, long_again, longer;
    const auto long_text = [&](Run& r, int n, Rows& rows) {
        rows.clear();
        Rows prompt;
        if (!r.read(t, 0, n, n, &prompt)) return false;
        rows.push_back(prompt.back()), rows.push_back(prompt[1000]), rows.push_back(prompt[2050]);
        for (int i = 0; i < 4; ++i) {
            std::vector<float> l;
            int32_t pick = 0;
            if (!r.step(&t[static_cast<size_t>(n + i)], 1, n + i, &pick, &l)) return false;
            rows.push_back(std::move(l));
        }
        return true;
    };
    ok = long_text(all, 2100, long_rows) && long_text(all, 2100, long_again);
    check(ok && long_rows == long_again, "a prompt of 2,100 tokens and 4 written behind it: the same bits in two reads" + (ok ? std::string() : ": " + all.err));
    ok = long_text(all, 6200, longer);
    check(ok, "a prompt of 6,200 tokens is read" + (ok ? std::string() : ": " + all.err));
    // almost no room for experts on the card: the least reserve with which the model still loads
    size_t free = 0, total = 0;
    cudaMemGetInfo(&free, &total);
    int lo = 0, hi = static_cast<int>(free >> 20);   // loads with lo, not with hi
    while (hi - lo > 1) {
        Run probe;
        (probe.open(pack, 0, (lo + hi) / 2) ? lo : hi) = (lo + hi) / 2;
    }
    {
        Run few;
        if (!few.open(pack, 0, lo)) return check(false, "the pack loads with " + std::to_string(lo) + " MiB kept free: " + few.err);
        // the K/V of 6,200 positions takes the places the experts had while the conversation was short
        Rows few_rows, few_long;
        ok = long_text(few, 6200, few_long);
        const double off = few.s().off_card_expert_share();
        std::printf("     %d MiB kept free of %zu, 6,200 positions: %.0f %% of the experts have no place on the card\n", lo, free >> 20, 100.0 * off);
        // the model's estimate of its own bytes can leave more than these small experts take: then this card did not test it
        if (off > 0.0) check(true, "with the card kept nearly full and a long conversation some experts have no place on it");
        else std::printf("skip every expert still had a place: experts off the card were NOT tested on this card\n");
        check(ok && few_long == longer, "experts off the card: the long prompt and the tokens written behind it have the same bits" + (ok ? std::string() : ": " + few.err));
        if (ok && few_long != longer) std::printf("     off by %s of their size\n", num(apart(few_long, longer)).c_str());
        ok = short_text(few, t, 40, 8, few_rows);
        check(ok && few_rows == whole, "afterwards a short prompt and written tokens have the bits they had with every expert on the card" + (ok ? std::string() : ": " + few.err));
        if (ok && few_rows != whole) std::printf("     off by %s of their size\n", num(apart(few_rows, whole)).c_str());
    }   // its memory goes before the next loads
    // a card that holds part of the experts and still reads long chunks: their buffers borrow experts' places for the chunk
    // and give them back to the tokens written behind it (Stage::ready). Less kept free than the least, step by step, until
    // a load lends places: with too few places, or all experts and room to spare, the buffers have memory of their own.
    bool apart = false;
    for (int less = 1; less <= 64 && less <= lo; ++less) {
        Run part;
        if (!part.open(pack, 0, lo - less)) return check(false, "the pack loads with " + std::to_string(lo - less) + " MiB kept free: " + part.err);
        const double out = part.s().off_card_expert_share();
        if (out == 0.0) break;
        if (part.chunk() <= 512) continue;
        const int64_t lent = part.m.lent_places();
        if (lent == 0 && apart) continue;   // one load with the buffers apart is run, and every one that lends until one passes
        Rows part_long, part_rows;
        ok = long_text(part, 6200, part_long);
        std::printf("     %d MiB kept free, %d tokens at a time, %.0f %% of the experts without a place at the start, %lld places lent to long chunks\n", lo - less, part.chunk(),
                    100.0 * out, static_cast<long long>(lent));
        const std::string where = lent > 0 ? "long chunks' buffers in experts' places" : "long chunks' buffers in memory of their own beside a card of few experts";
        check(ok && part_long == longer, where + ": the long prompt and the tokens written behind it have the same bits" + (ok ? std::string() : ": " + part.err));
        ok = short_text(part, t, 40, 8, part_rows) && long_text(part, 2100, part_long);
        check(ok && part_rows == whole && part_long == long_rows, where + ": then a short prompt, written tokens and a long prompt again have their bits" + (ok ? std::string() : ": " + part.err));
        if (lent > 0) return;
        apart = true;
    }
    std::printf("skip no load lent experts' places to chunks over 512 tokens: buffers in experts' places were NOT tested on this card\n");
}

/// What --gpu-mode auto asks of each card before it divides the layers.
void auto_rule(const std::string& dir) {
    namespace q = models::qwen35;
    const std::string path = dir + "/moe.basalt";
    std::string err;
    core::ModelFile file;
    q::oldgpu::Pack pack;
    platform::MappedFile map;
    if (!file.open(path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) return check(false, "the pack opens: " + err);
    pack.file = std::make_unique<GgufFile>(path);
    for (const TensorInfo& t : pack.file->tensors()) pack.tensors[t.name] = &t;
    pack.geo = q::geometry(*pack.file, err);
    if (!err.empty() || !q::oldgpu::Model::open_experts(path, pack, map, err)) return check(false, "the pack's experts open: " + err);
    q::oldgpu::Stage::Setup s;
    s.pack = &pack, s.file = map.data();
    s.last = pack.geo.n_layers;
    s.context = 8192, s.chunk = 2048;
    s.keep_free = 64ull << 20;
    for (int32_t l = 0; l < pack.geo.n_layers; ++l)
        for (int32_t e = 0; e < pack.geo.moe_experts; ++e) s.ranked.emplace_back(l, e);
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    s.least_cc = major * 10 + minor;
    s.half_cores = core::devices_tensor_cores({0});
    q::oldgpu::Stage::Need n;
    if (!q::oldgpu::Stage::need(s, n, err)) return check(false, "the stage is counted: " + err);
    const uint64_t beside = n.main + s.keep_free;
    bool all = true;
    uint64_t places = 0, some = 0;
    bool ok = q::oldgpu::Stage::holds_all(s, beside + n.expert_bytes, all, some, err);
    check(ok && !all, "a card with room for just the experts' bytes in the pack does not hold them all (the tier keeps more free): " + std::to_string(n.experts) + " experts, " + std::to_string(n.expert_bytes) + " bytes");
    ok = q::oldgpu::Stage::holds_all(s, beside + (1ull << 40), all, places, err);
    // a place is the expert's bytes and what its last loads read past, rounded up to 256: no less than the bytes
    check(ok && all && places >= n.expert_bytes, "every expert has a place in a card with room to spare; the places take " + std::to_string(places) + " bytes");
    const uint64_t enough = beside + places + core::ExpertCache::kReadPast;
    ok = q::oldgpu::Stage::holds_all(s, enough, all, some, err);
    check(ok && all && some == places, "a card with the places' bytes and what the tier keeps free holds them all");
    ok = q::oldgpu::Stage::holds_all(s, enough - 1, all, some, err);
    check(ok && !all, "with a byte less it does not");
    ok = q::oldgpu::Stage::holds_all(s, beside - 1, all, some, err);
    check(ok && !all && some == 0, "nor a card the stage itself does not fit");
}

void drafter(const std::string& dir) {
    const std::string pack = dir + "/moe.basalt";
    const std::vector<int32_t> t = text(40, 23);
    constexpr int kWrite = 40;
    // plain decoding
    std::vector<int32_t> plain;
    {
        Run r;
        Rows rows;
        if (!r.open(pack, 0) || !r.read(t, 0, 40, 40, &rows)) return check(false, "plain decoding starts: " + r.err);
        plain.push_back(top(rows.back()));
        for (int i = 0; i < kWrite; ++i) {
            int32_t pick = 0;
            if (!r.step(&plain.back(), 1, 40 + i, &pick, nullptr)) return check(false, "plain decoding: " + r.err);
            plain.push_back(pick);
        }
    }
    Run r;
    Rows rows;
    if (!r.open(pack, 8)) return check(false, "the pack loads with its drafter: " + r.err);
    const int most = r.s().max_window();
    check(most == 8, "windows hold up to 8 rows (" + std::to_string(most) + ")");
    if (most < 2 || !r.read(t, 0, 40, 40, &rows)) return check(false, "the prompt is read with the drafter: " + r.err);
    std::vector<int32_t> got = {top(rows.back())};
    int drafted = 0, kept = 0, windows = 0;
    bool ok = true;
    while (ok && static_cast<int>(got.size()) <= kWrite) {
        const int64_t pos = 40 + static_cast<int64_t>(got.size()) - 1;
        int32_t window[8], picks[8], ids[8];
        float chance[8];
        int n = 0;
        window[0] = got.back();
        if (windows % 3 == 0) {   // the drafter's own
            model::Result d = r.s().draft_begin(got.back(), pos, most - 1);
            if (d.ok()) d = r.s().draft_end(ids, chance, most - 1, n, {});
            if (!d.ok()) { r.err = d.message, ok = false; break; }
            drafted += n;
        } else {                  // the tokens plain decoding wrote, with a wrong one in every other window
            n = std::min<int>(most - 1, static_cast<int>(plain.size() - got.size()));
            for (int i = 0; i < n; ++i) ids[i] = plain[got.size() + static_cast<size_t>(i)];
            if (windows % 3 == 2 && n > 2) ids[2] = (ids[2] + 1) % 256;
        }
        for (int i = 0; i < n; ++i) window[1 + i] = ids[i];
        ok = r.step(window, 1 + n, pos, picks, nullptr);
        if (!ok) break;
        int keep = 0;
        while (keep < n && ids[keep] == picks[keep]) ++keep;
        for (int i = 0; i <= keep; ++i) got.push_back(picks[i]);
        kept += keep, ++windows;
    }
    check(ok, "windows of drafts run" + (ok ? std::string() : ": " + r.err));
    got.resize(std::min(got.size(), plain.size()));
    plain.resize(got.size());
    std::printf("     %d windows, %d of the drafter's tokens proposed, %d draft rows kept\n", windows, drafted, kept);
    check(ok && got == plain, "windows of drafts, right and wrong, write the " + std::to_string(plain.size()) + " tokens plain decoding writes");
    check(kept > 0, "some windows kept more than their first row");
}

/// Several conversations: fused written rows have each chat's bits of an own runtime, prompts and turns.
void several(const std::string& dir) {
    for (const char* name : {"/moe.basalt", "/dense.basalt"}) {
        const std::string pack = dir + name, tag = std::string(name + 1);
        const std::vector<int32_t> t0 = text(48, 101), t1 = text(55, 202);
        const int p0 = 30, p1 = 37, steps = 8;
        Run solo[2], both;
        bool ok = solo[0].open(pack, 0) && solo[1].open(pack, 0) && both.open(pack, 0, -1, 8192, 2);
        check(ok, tag + ": one runtime with two conversations opens" + (ok ? std::string() : ": " + solo[0].err + solo[1].err + both.err));
        if (ok) check(both.m.slots_rows() > 0, tag + ": the runtime takes two rows in one fused pass");
        if (!ok) continue;
        Rows prompt[2], written[2], prompt_both[2], written_both[2];
        ok = solo[0].read(t0, 0, p0, p0, &prompt[0]) && solo[1].read(t1, 0, p1, p1, &prompt[1]) &&
             both.read_slot(0, t0, 0, p0, p0, &prompt_both[0]) && both.read_slot(1, t1, 0, p1, p1, &prompt_both[1]);
        check(ok, tag + ": each conversation's prompt is read" + (ok ? std::string() : ": " + solo[0].err + solo[1].err + both.err));
        if (!ok) continue;
        check(prompt_both[0] == prompt[0] && prompt_both[1] == prompt[1], tag + ": prompt logits have the bits of each conversation alone");
        for (int i = 0; i < 2; ++i) {
            const auto& t = i == 0 ? t0 : t1;
            const int base = i == 0 ? p0 : p1;
            for (int k = 0; k <= steps; ++k) {
                int32_t pick = 0;
                std::vector<float> l;
                ok = ok && solo[i].step(&t[static_cast<size_t>(base + k)], 1, base + k, &pick, &l) && (written[i].push_back(std::move(l)), true);
            }
        }
        check(ok, tag + ": the conversations write alone" + (ok ? std::string() : ": " + solo[0].err + solo[1].err));
        for (int k = 0; k < steps; ++k) {
            model::DecodeRequest r[2];
            std::vector<float> l[2];
            int32_t pick[2] = {0, 0};
            model::ModelSession* ss[2] = {&both.s(0), &both.s(1)};
            for (int i = 0; i < 2; ++i) {
                const auto& t = i == 0 ? t0 : t1;
                const int base = i == 0 ? p0 : p1;
                r[i].tokens = &t[static_cast<size_t>(base + k)], r[i].n_tokens = 1, r[i].pos = base + k, r[i].row_tokens = &pick[i];
                l[i].assign(static_cast<size_t>(both.m.desc().n_vocab), 0.0f);
                r[i].logits = l[i].data();
            }
            const model::Result got = both.s(0).decode_batch(ss, r, 2);
            ok = got.ok();
            both.err = got.message;
            if (!ok) break;
            written_both[0].push_back(std::move(l[0])), written_both[1].push_back(std::move(l[1]));
        }
        check(ok, tag + ": fused written passes run" + (ok ? std::string() : ": " + both.err));
        if (ok) {
            const bool same_bits = std::equal(written_both[0].begin(), written_both[0].end(), written[0].begin()) &&
                                   std::equal(written_both[1].begin(), written_both[1].end(), written[1].begin());
            check(same_bits, tag + ": fused rows have each conversation's bits alone");
        }
        // after the fused pass each conversation writes alone, at its own position, with its own bits
        for (int i = 0; ok && i < 2; ++i) {
            const auto& t = i == 0 ? t0 : t1;
            const int pos = (i == 0 ? p0 : p1) + steps;
            std::vector<float> l(static_cast<size_t>(both.m.desc().n_vocab), 0.0f);
            int32_t pick = 0;
            model::DecodeRequest q;
            q.tokens = &t[static_cast<size_t>(pos)], q.n_tokens = 1, q.pos = pos, q.row_tokens = &pick, q.logits = l.data();
            const model::Result got = both.s(i).decode_window(q);
            ok = got.ok();
            if (!ok) both.err = got.message;
            else check(l == written[i][static_cast<size_t>(steps)], tag + ": conversation " + std::to_string(i) + " alone after a fused pass has its bits");
        }
        if (ok) check(true, tag + ": both conversations continue alone after fused passes");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_TINY_QWEN35MOE");
    const std::string dir = argc > 1 ? argv[1] : env != nullptr ? env : "";
    int cards = 0;
    if (dir.empty() || !std::filesystem::exists(dir + "/moe.basalt") || cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("qwen35_oldgpu_moe_test: no card or no packs (tools/convert/make_tiny_qwen35moe_packs.py DIR)\n");
        return 77;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) std::printf("card 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    same_as_dense(dir);
    pieces_and_places(dir);
    auto_rule(dir);
    drafter(dir);
    several(dir);
    std::printf("qwen35_oldgpu_moe_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
