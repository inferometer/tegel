// tests/model/conversation_session_test.cpp - the logits a prompt read hands out, over a conversation that only counts.
#include "model/conversation_session.hpp"
#include "model/conversation_slots.hpp"
#include "model/window_prices.hpp"
#include "../platform/address_limit.hpp"

#include "basalt/core/conversation_memory.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <utility>
#include <vector>

using namespace basalt::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

/// Takes three tokens a feed; a row's logits are its position and its token.
class Counting : public Conversation {
public:
    int64_t vocab() const override { return 2; }
    int64_t max_context() const override { return 100; }
    int64_t position() const override { return pos_; }
    bool reset() override { return pos_ = 0, true; }
    int feed_rows() const override { return rows; }
    int checkpoint_rows() const override { return apart; }
    int rows = 3, apart = 1;
    void reading(int64_t tokens, bool) override { left_ = tokens; }
    int64_t unread() const { return left_; }
    void coming(std::span<const int32_t> tokens) override { coming_ = tokens; }
    std::span<const int32_t> coming_;
    bool fed_as_told = true;
    void no_logits() override { told_ = true; }
    int unasked = 0;   // prompt feeds that came with no_logits()
    bool feed(const int32_t* t, int n, bool prompt) override {
        unasked_ = std::exchange(told_, false) && prompt;   // the word holds for one feed
        unasked += unasked_;
        fed_.assign(t, t + n);
        if (prompt) left_ -= n;
        if (prompt) fed_as_told &= t >= coming_.data() && t + n <= coming_.data() + coming_.size();
        pos_ += n;
        settled_ = !prompt;
        return true;
    }
    bool settle() override { return settled_ = true; }
    bool logits(int row, std::vector<float>& out) override {
        if (!settled_ || unasked_ || row < 0 || row >= (int) fed_.size()) return false;
        out = {(float) (pos_ - (int64_t) fed_.size() + row), (float) fed_[(size_t) row]};
        return true;
    }
    void running_state(basalt::core::RunningState&) const override {}
    void restored(int64_t position) override { pos_ = position; }
    ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<ModelSession::CardKv> card_kv() const override { return {}; }
    basalt::model::WeightPlaces weight_places() const override { return {.experts_vram = 5, .experts_ram = 7, .experts_file = 0, .trunk_host = 3}; }
    const std::string& error() const override { return error_; }
    int window_rows() const override { return 4; }
    bool keep(int64_t position) override {
        if (position > pos_ || position <= pos_ - (int64_t) fed_.size()) return false;
        pos_ = position;
        return true;
    }
    bool drafter = true;
    double off_card_expert_share() const override { return 0.75; }
    bool drafts() const override { return drafter; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override {
        for (made = 0; made < n && (made == 0 || need(made, n)); ++made) {
            ids[made] = anchor + 1 + made;
            chance[made] = 1.0f - 0.25f * (float) made;
        }
        return true;
    }

protected:
    int64_t pos_ = 0, left_ = 0;
    bool settled_ = false, told_ = false, unasked_ = false;
    std::vector<int32_t> fed_;
    std::string error_ = "counting";
};

/// Cells in RAM that stand for a card's: two layers of pages of 4 positions and pooled rows of 8, a byte a position and part.
class Celled : public Counting {
public:
    std::vector<ConversationCells> cells(int64_t positions) const override {
        std::vector<ConversationCells> all;
        for (int l = 0; l < 2; ++l) {
            ConversationCells& c = all.emplace_back();
            c.shape.cells = (positions + 3) / 4 * 4, c.shape.page_size = 4, c.shape.heads = 1, c.shape.head_dim = 1;
            c.shape.pooled_rows = positions / 8 + 1, c.shape.idx_dim = 2;
            c.parts[0] = {const_cast<uint8_t*>(kv[l]), (size_t) c.shape.cells};
            c.parts[1] = {const_cast<uint8_t*>(kv[l]) + 100, (size_t) c.shape.cells};
            c.parts[4] = {const_cast<uint8_t*>(kv[l]) + 200, (size_t) c.shape.pooled_rows * 2};
        }
        return all;
    }
    int64_t pooled_cells() const override { return 8; }
    bool copy_cells(int, void* to, const void* from, size_t bytes, bool) override { return copied += bytes, std::memcpy(to, from, bytes), true; }
    void write(int64_t from, int64_t to, uint8_t salt) {
        for (auto& l : kv)
            for (int64_t p = from; p < to; ++p) l[p] = (uint8_t) (p + salt), l[100 + p] = (uint8_t) (2 * p + salt), l[200 + p / 8 * 2] = (uint8_t) (p + salt);
    }
    uint8_t kv[2][240] = {};
    size_t copied = 0;
};

/// A conversation leaves for RAM and returns; the next time it leaves only what was written since is copied.
static void parked_cells() {
    using namespace basalt::core;
    Celled c;
    const auto s = make_conversation_session(c, "none");
    c.write(0, 30, 3);
    std::vector<ConversationKv> first, plain, again;
    check(s->save_cells(first, 30).ok() && c.copied == s->cells_bytes(30), "all cells leave the first time");
    size_t full = 7, sum = 0;
    for (const size_t n : s->park_prefault_sizes(30)) sum += n;
    check(s->park_cells_bytes(30, full) == s->cells_bytes(30) && full == 0 && sum == s->cells_bytes(30), "the sizes of its buffers");
    Celled other;
    const auto t = make_conversation_session(other, "none");
    check(t->restore_cells(first, 30).ok() && std::memcmp(other.kv, c.kv, sizeof c.kv) == 0, "and return");

    ConversationKvReuse reuse{std::move(first), 30, 21, {}};   // read again from position 21 on
    other.write(21, 37, 90);
    check(t->reuses_restored_cells() && t->cells_capture_bytes(37, &reuse) >= t->cells_bytes(37), "the retained buffers count");
    check(t->save_cells(plain, 37).ok(), "a full copy");
    other.copied = 0;
    size_t reused = 0;
    check(t->save_reusing_cells(again, 37, reuse, &reused).ok() && reused == 2 * (20 + 20 + 2 * 2) && other.copied + reused == t->cells_bytes(37),
          "only pages and rows from the first new token on are copied");
    bool same = again.size() == plain.size();
    for (size_t l = 0; same && l < plain.size(); ++l)
        same = again[l].k == plain[l].k && again[l].v == plain[l].v && again[l].pooled == plain[l].pooled && again[l].cells == plain[l].cells &&
               again[l].pooled_rows == plain[l].pooled_rows;
    check(same, "and the image is that of a full copy");
    ConversationKvReuse wrong{std::move(again), 37, 38, {}};
    check(t->cells_capture_bytes(37, &wrong) == SIZE_MAX, "buffers that cannot hold what they claim are not used");
    check(t->save_reusing_cells(first, 37, wrong, &reused).ok() && reused == 0 && first[0].k == plain[0].k, "but copied anew");
}

static bool same_cells(const std::vector<basalt::core::ConversationKv>& a, const std::vector<basalt::core::ConversationKv>& b) {
    bool same = a.size() == b.size();
    for (size_t l = 0; same && l < a.size(); ++l) same = a[l].k == b[l].k && a[l].v == b[l].v && a[l].pooled == b[l].pooled;
    return same;
}

/// Conversations that begin alike store that start once. It is never written, and it goes with its last holder.
static void shared_start() {
    using namespace basalt::core;
    static std::map<const void*, size_t> locked;   // a lock taken twice or given back twice would show here
    static const HostRangeLock lock{[](const void* p, size_t n) { return locked.emplace(p, n).second ? n : 0; },
                                    [](const void* p, size_t) { check(locked.erase(p) == 1, "a range is unlocked once"); }};
    ConversationCheckpoint root;   // 13 tokens: 3 whole pages of 4 and 1 pooled row of 8 are shared
    root.source = ConversationCheckpoint::kRoot;
    root.ids.assign(13, 7);
    root.state_a.assign(50, 9);
    const size_t shared = 2 * (12 + 12 + 2);
    Celled c;
    const auto s = make_conversation_session(c, "none");
    ConversationCache cache((size_t) 1 << 26, 8);
    cache.set_lock(&lock, (size_t) 1 << 26);
    // parks the session's cells as the server does; `with_root`: the conversation has a root checkpoint
    const auto park = [&](int positions, int32_t name, bool with_root, bool put) {
        SavedConversation image;
        std::vector<ConversationKv> plain;
        check(s->save_cells(plain, positions).ok(), "a full copy to compare with");
        image.live.ids.assign((size_t) positions, name);
        image.start = cache.origin();
        ConversationKvReuse reuse = cache.take_reuse();
        const bool had = image.start != nullptr;
        size_t reused = 0;
        c.copied = 0;
        check(s->save_sharing_cells(image.kv, positions, reuse, &reused, with_root ? &root : nullptr, image.start).ok(), "it parks");
        check(same_cells(image.kv, plain), "the image reads as a full copy");
        const size_t ends = !had && image.start ? 2 * (4 + 4 + 2) : 0;   // a new start also has the page and the pooled row its root ends in
        check(c.copied + reused == s->cells_bytes(positions) + ends && (!had || reused >= shared), "what is shared or retained is not copied");
        cache.set_origin(image.start);
        if (put) check(cache.put(std::move(image)), "it is kept");
    };
    c.write(0, 30, 3);
    std::vector<ConversationKv> as_parked;
    check(s->save_cells(as_parked, 30).ok(), "the first one's cells");
    park(30, 1, true, true);
    check(cache.starts() == 1 && cache.origin()->tokens() == 13 && cache.origin()->cell_bytes() == shared, "the first one makes the start");
    const size_t start = cache.starts_bytes(), one = cache.bytes();
    c.write(13, 40, 90);   // a second conversation goes on from the root
    cache.limit_reuse(13);
    park(40, 2, true, true);
    check(cache.starts() == 1 && cache.starts_bytes() == start && cache.size() == 2, "the second one shares it");
    check(cache.origin()->root.ids == root.ids && locked.size() > 0 && cache.locked_bytes() <= cache.bytes(), "one start, locked once");

    // the second comes back from RAM; its next park copies only what is new
    SavedConversation back = cache.take(1);
    Celled second;
    const auto t = make_conversation_session(second, "none");
    check(t->restore_cells(back.kv, 40).ok() && std::memcmp(second.kv[0], c.kv[0], 40) == 0, "it comes back whole");
    const auto held = back.start;
    cache.limit_reuse(0);
    cache.set_origin(back.start);
    cache.retain(std::move(back.kv), 40);
    back = {};
    // its system prompt is edited at token 5: the retained buffers begin with the shared cells and must not be written
    std::vector<ConversationKv> before = held->kv;
    c.write(5, 40, 17);
    cache.limit_reuse(5);
    check(cache.origin() == nullptr, "an edit inside the start ends the sharing");
    check(s->cells_capture_bytes(40, cache.peek_reuse(nullptr)) >= s->cells_bytes(40), "the park asks for the cells it can no longer share");
    park(40, 2, true, true);
    check(same_cells(before, held->kv), "the shared cells are as they were");
    check(cache.starts() == 1, "retained cells are parked whole");

    // the first one's image still reads right, then everything goes, oldest first
    SavedConversation first = cache.take(0);
    check(same_cells(first.kv, as_parked), "the first one is as it was parked");
    check(cache.put(std::move(first)), "it goes back");
    before.clear();
    const_cast<std::shared_ptr<const ConversationStart>&>(held).reset();
    cache.evict_until_fits([&] { return cache.size() == 0; }, [] {});
    check(cache.starts() == 1 && cache.bytes() == cache.starts_bytes(), "the start stays for the next one");
    cache.drop_last_start();
    check(cache.bytes() == 0 && cache.starts() == 0 && cache.locked_bytes() == 0 && locked.empty(), "nothing is left, and nothing is locked");
    check(cache.take_freed() > 0 && one > start, "and it counts as freed");

    // a request that reads another conversation from its first token, and nobody told the cache: the start is not taken for its cells
    {
        Celled own;
        const auto u = make_conversation_session(own, "none");
        std::vector<ConversationKv> kv, plain;
        ConversationKvReuse none;
        std::shared_ptr<const ConversationStart> origin;
        const std::vector<int32_t> ids(40, 6);
        const auto read = [&](int64_t from, uint8_t salt) {
            PrefillRequest r;
            r.tokens = ids.data(), r.n_tokens = (int) (40 - from), r.pos = from;
            check(u->running_restored(from, nullptr).ok() && u->prefill_chunk(r).ok(), "it reads");
            own.write(from, 40, salt);
        };
        const auto parks = [&](bool shared, const char* what) {
            check(u->save_cells(plain, 40).ok() && u->save_sharing_cells(kv, 40, none, nullptr, &root, origin).ok() && same_cells(kv, plain), what);
            check((kv[0].k.shared_size() > 0) == shared, what);
        };
        read(0, 3), parks(true, "the first conversation makes a start");
        const auto made = origin;
        read(13, 50), parks(true, "one that goes on from it shares it");
        check(origin == made, "the same one");
        read(0, 71);
        check(u->save_sharing_cells(kv, 40, none, nullptr, nullptr, origin).ok() && u->save_cells(plain, 40).ok() && same_cells(kv, plain) && origin == nullptr,
              "one read from its first token has its own cells");
    }

    // the start outlives the one that made it while another holds it
    c.write(0, 30, 3);
    park(30, 1, true, true);
    c.write(13, 40, 90);
    cache.limit_reuse(13);
    park(40, 2, true, true);
    cache.set_origin(nullptr);
    { const SavedConversation gone = cache.take(0); }
    check(cache.starts() == 1 && cache.size() == 1, "the second one keeps it");
    { const SavedConversation gone = cache.take(0); }
    check(cache.starts() == 1 && cache.size() == 0, "and the cache after that");

    // a new conversation finds it with nobody else left, and goes on from its root
    std::vector<int32_t> prompt(40, 5);
    std::copy(root.ids.begin(), root.ids.end(), prompt.begin());
    ConversationCache::Match found = cache.best(prompt, {}, true);
    check(found.start != nullptr && found.tokens == 13 && !found.live && !cache.shares_start_only(found), "it is found");
    check(cache.best(std::vector<int32_t>(40, 5), {}, true).tokens == 0 && cache.best(prompt, {}, false).tokens == 0, "but not for another prompt");
    {
        const SavedConversation image = cache.take(found);
        found.start.reset();
        Celled fresh;
        const auto n = make_conversation_session(fresh, "none");
        check(image.live.ids == root.ids && image.live.state_a == root.state_a && image.checkpoints.size() == 1, "with its state");
        check(n->restore_cells(image.kv, 13).ok(), "its cells return");
        check(std::memcmp(fresh.kv[1], c.kv[1], 13) == 0 && std::memcmp(fresh.kv[1] + 100, c.kv[1] + 100, 13) == 0 &&
                  std::memcmp(fresh.kv[1] + 200, c.kv[1] + 200, 2) == 0, "up to its last token, in the middle of a page");
        check(cache.starts() == 1, "and it stays");
    }
    cache.drop_last_start();
    check(cache.starts() == 0 && cache.bytes() == 0 && locked.empty(), "until its RAM is needed");

    // a park that ends before the image is kept, and a restore whose request is cancelled
    park(40, 3, true, false);
    check(cache.starts() == 1 && cache.size() == 0, "only the session holds it");
    cache.set_origin(nullptr);
    cache.drop_last_start();
    check(cache.starts() == 0 && cache.bytes() == 0 && locked.empty(), "a cancelled park leaves nothing");
    park(40, 3, true, true);
    { SavedConversation incoming = cache.take(0); check(cache.put(std::move(incoming)), "a cancelled restore puts it back"); }
    check(cache.starts() == 1 && cache.size() == 1, "with its start");

    // the budget holds: a start and its conversation count together
    {
        ConversationCache small(cache.bytes() - 1, 8), enough(cache.bytes(), 8);
        SavedConversation image = cache.take(0);
        check(!small.put(std::move(image)) && small.size() == 0 && !image.kv.empty(), "over the budget by a byte it is refused, and still there");
        check(enough.put(std::move(image)) && enough.size() == 1, "with that byte it is kept");
        check(cache.put(enough.take(0)), "it goes back");
    }
    {   // one that cannot fit with its start, or beside the start of the chat in the session, moves no other chat out
        SavedConversation image = cache.take(0);
        const auto began = image.start;
        const size_t own = image.bytes();
        const auto others = [&](ConversationCache& to) {
            for (int32_t name = 1; name <= 2; ++name) {
                SavedConversation other;
                other.live.ids.assign(4, name);
                check(to.put(std::move(other)), "another chat is parked");
            }
        };
        ConversationCache with_start(own + began->bytes() - 1, 8), beside(own + began->bytes() - 1, 8);
        others(with_start);
        check(!with_start.put(std::move(image)) && with_start.size() == 2, "with its start");
        others(beside);
        beside.set_origin(began);
        check(!beside.make_room(own) && beside.size() == 2, "beside the session's start");
        check(cache.put(std::move(image)), "it goes back");
    }
    cache.clear();
    check(cache.bytes() == 0 && cache.starts() == 0 && locked.empty(), "clearing leaves nothing");
    park(30, 4, false, true);
    check(cache.starts() == 0, "without a root there is no start");
}

/// A window's rows, dropping some of them, and drafts.
static void windows() {
    Counting c;
    const auto s = make_conversation_session(c, "none");
    check(s->max_window() == 4 && s->copy_drafts(), "the session takes the conversation's windows");
    const std::vector<int32_t> tokens = {0, 9, 0, 9, 5};
    int32_t picks[4] = {-1, -1, -1, -1}, next = -1;
    DecodeRequest d;
    d.tokens = tokens.data();
    d.n_tokens = 4;
    d.row_tokens = picks;
    d.next_token = &next;
    check(s->decode_window(d).ok(), "a window decodes");
    check(picks[0] == 0 && picks[1] == 1 && picks[2] == 0 && picks[3] == 1 && next == 1, "each row draws from its own logits");
    float row[2] = {};
    check(s->copy_logits(2, row).ok() && row[0] == 2.0f && row[1] == 0.0f, "a middle row's logits");
    check(!s->copy_logits(4, row).ok(), "no logits past the window");
    const int kept = 2;
    ModelSession* const self = s.get();
    check(s->decode_kept(&self, &kept, 1).ok() && c.position() == 2, "the rows past the kept ones are dropped");
    d.pos = 1;
    d.n_tokens = 1;
    check(s->decode_window(d).ok() && c.position() == 2, "a request inside the last window drops what follows it");
    d.pos = 0;
    d.n_tokens = 5;
    check(!s->decode_window(d).ok(), "a window past the conversation's is refused");

    int32_t ids[3] = {};
    float chance[3] = {};
    int n = 0;
    check(s->draft_begin(7, 2, 8).ok() && s->draft_end(ids, chance, 3, n, {}).ok() && n == 3 && ids[0] == 8 && ids[2] == 10,
          "as many drafts as a window has room for");
    const auto need = [](const float* conf, int j, int) { return conf[j] > 0.8f; };
    check(s->draft_begin(7, 2, 3).ok() && s->draft_end(ids, chance, 3, n, need).ok() && n == 2, "the caller stops the drafts by their chance");

    // windows without a draft layer: the engine fills them with its own proposals (lookup in the conversation)
    c.drafter = false;
    d.pos = 2;
    d.n_tokens = 4;
    check(s->copy_drafts() && s->decode_window(d).ok() && c.position() == 6, "a window of the engine's drafts decodes");
    check(s->off_card_expert_share() == 0.75, "the draft policy's first guess of a row's cost sees the experts in RAM");
    check(s->draft_begin(7, 3, 3).status == basalt::model::Status::NotImplemented && c.position() == 6,
          "no drafter: the window's rows stay until the engine says which it keeps");
    check(s->decode_kept(&self, &kept, 1).ok() && c.position() == 4, "the refused proposals are dropped");
}

/// Three tokens of 40, 35 and 25 %.
class Loaded final : public Counting {
public:
    int64_t vocab() const override { return 3; }
    bool logits(int, std::vector<float>& out) override { return out = {std::log(0.40f), std::log(0.35f), std::log(0.25f)}, true; }
};

/// A pick the grammar or a bias refuses says nothing about the pick that takes its place: what is left keeps its shares.
static void redraws() {
    Loaded c;
    const auto s = make_conversation_session(c, "none");
    basalt::kernels::SamplerParams p;
    p.top_k = 0;
    const int32_t fed = 0;
    int32_t pick = -1, again = -1;
    DecodeRequest d;
    d.tokens = &fed, d.n_tokens = 1, d.next_token = &pick, d.sampling = &p;
    const uint32_t mask = 0b110;
    const float ban[3] = {-INFINITY, 0.0f, 0.0f};
    int refused = 0, second[2] = {};
    for (p.counter = 0; p.counter < 20000; ++p.counter) {
        s->running_restored(0, nullptr);
        if (!s->decode_window(d).ok()) return check(false, "a row to refuse");
        if (pick != 0) continue;
        ++refused;
        for (const bool masked : {true, false}) {
            check(s->resample_row(0, masked ? &mask : nullptr, masked ? nullptr : ban, again).ok() && again > 0, "the refused token does not come again");
            second[masked] += again == 1;
        }
    }
    for (const int n : second) check(std::abs((double) n / refused - 0.35 / 0.60) < 0.03, "the tokens left keep their shares");
}

/// A setting the session cannot draw with is named before the window, and the next request draws.
static void refusals() {
    Counting c;
    const auto s = make_conversation_session(c, "none");
    basalt::kernels::SamplerParams p;
    p.think_temperature = 0.4f;
    check(s->sampling_refusal(p).starts_with("thinking_temperature"), "a thinking temperature is refused by name");
    p = {};
    p.think_temperature = 0.4f, p.tfs_z = p.typical_p = p.top_a = p.xtc_prob = 0.5f, p.dyna_high = p.dyna_low + 1.0f, p.smooth_factor = 0.5f;
    for (int named = 0; named < 7; ++named) {
        const std::string why = s->sampling_refusal(p), field = why.substr(0, why.find_first_of(",:"));
        check(!field.empty() && (s->info_words() + ",").find(field + ",") != std::string::npos, "the INFO line names each field that is refused");
        if (field == "thinking_temperature") p.think_temperature = -1.0f;
        else if (field == "tfs") p.tfs_z = 0.0f;
        else if (field == "typical") p.typical_p = 0.0f;
        else if (field == "top_a") p.top_a = 0.0f;
        else if (field == "xtc_probability") p.xtc_prob = 0.0f;
        else if (field == "dynatemp_min") p.dyna_high = p.dyna_low;
        else p.smooth_factor = 0.0f;
    }
    p.penalty_last_n = 64;
    p.penalty_freq = p.penalty_present = 0.5f;
    check(s->sampling_refusal(p).empty(), "the penalties are drawn with");
    const int32_t token = 9, history[2] = {0, 1};
    int32_t next = -1;
    DecodeRequest d;
    d.tokens = &token;
    d.n_tokens = 1;
    d.next_token = &next;
    d.sampling = &p;
    d.history = history;
    d.history_len = 2;
    check(s->decode_window(d).ok() && next >= 0, "the next request draws");
}

/// Finds the likeliest tokens itself, three more than asked for, and counts the rows of logits it hands out.
class Listing final : public Counting {
public:
    static constexpr int kVocab = 400;
    int whole_rows = 0, lists = 0;
    bool finds = true;
    int most = kVocab;   // tokens a list may hold
    static float value(int row, int32_t token, int v) { return (float) ((v * 37 + token * 11 + row * 5) % 101) * 0.1f; }
    int64_t vocab() const override { return kVocab; }
    bool feed(const int32_t* t, int n, bool prompt) override {
        tokens_.assign(t, t + n);
        return Counting::feed(t, n, prompt);
    }
    bool logits(int row, std::vector<float>& out) override {
        ++whole_rows;
        out.resize(kVocab);
        for (int v = 0; v < kVocab; ++v) out[(size_t) v] = value(row, tokens_[(size_t) row], v);
        return true;
    }
    bool shortlist(int row, int n, float temperature, ShortList& out) override {
        out = {};
        if (!finds || n > most) return true;
        ++lists;
        std::vector<int32_t> ids(kVocab);
        for (int v = 0; v < kVocab; ++v) ids[(size_t) v] = v;
        const auto at = [&](int32_t v) { return value(row, tokens_[(size_t) row], v); };
        std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return at(a) != at(b) ? at(a) > at(b) : a < b; });
        ids.resize((size_t) std::min(n + 3, kVocab));
        std::sort(ids.begin(), ids.end());
        for (const int32_t v : ids) out.ids.push_back(v), out.logits.push_back(at(v));
        if (temperature <= 0.0f) return true;
        out.sums.push_back({});
        for (int v = 0; v < kVocab; ++v) out.sums[0].weight += std::exp((double) at(v) / temperature);
        return true;
    }

private:
    std::vector<int32_t> tokens_;
};

/// A draw takes a row's likeliest tokens alone where they decide it, and picks what the whole row gives.
/// Windows of up to 16 copies that are read as a prompt is. A row is sure of its next token, (3 * position + 1) % 4, but at
/// position 5, where single rows give 40, 35 and 25 % and a prompt's rows 30, 25 and 45 %.
class Copying final : public Counting {
public:
    static constexpr int64_t kUnsure = 5;
    static int32_t sure(int64_t position) { return (int32_t) ((3 * position + 1) % 4); }
    int64_t vocab() const override { return 4; }
    int lookup_rows() const override { return 16; }
    bool lookup_held() const override { return true; }
    bool feed(const int32_t* t, int n, bool prompt) override {
        from_ = pos_;
        wide_ = !prompt && n > window_rows();
        return Counting::feed(t, n, prompt);
    }
    bool logits(int row, std::vector<float>& out) override {
        if (row < 0 || row >= (int) fed_.size()) return false;
        const int64_t at = pos_ - (int64_t) fed_.size() + row;
        ++asked;
        if (at != kUnsure) {
            out.assign(4, -20.0f);
            out[(size_t) sure(at)] = 0.0f;
        } else if (wide_) {
            out = {std::log(0.30f), std::log(0.25f), std::log(0.45f), -20.0f};
        } else {
            out = {std::log(0.40f), std::log(0.35f), std::log(0.25f), -20.0f};
        }
        return true;
    }
    bool keep(int64_t position) override {
        if (position > pos_ || position <= from_) return false;
        if (position == pos_) return true;
        return keep_exact(position);
    }
    bool keep_exact(int64_t position) override {
        if (position > pos_ || position <= from_) return false;
        ++cuts;
        pos_ = position;
        fed_.assign(1, 0);
        wide_ = false;
        return true;
    }
    int cuts = 0, asked = 0;

private:
    int64_t from_ = 0;
    bool wide_ = false;
};

/// The token behind a copy is no copy: it is drawn from its row computed again as a single row.
static void copies_end() {
    const auto window = [](int n, int32_t at_unsure) {
        std::vector<int32_t> t(1, 0);
        for (int q = 0; q + 1 < n; ++q) t.push_back(q == Copying::kUnsure ? at_unsure : Copying::sure(q));
        return t;
    };
    int32_t picks[16];
    int kept = 0;
    const auto run = [&](Copying& c, ModelSession& s, const std::vector<int32_t>& t, int32_t next, bool wanted, const basalt::kernels::SamplerParams* p = nullptr) {
        std::fill(picks, picks + 16, -1);
        kept = (int) t.size();
        DecodeRequest d;
        d.tokens = t.data(), d.n_tokens = (int) t.size(), d.row_tokens = picks, d.copy_next = next, d.rows_wanted = wanted, d.rows_kept = &kept, d.sampling = p;
        c.cuts = 0;
        return s.decode_window(d).ok();
    };
    {
        Copying c;
        const auto s = make_conversation_session(c, "none");
        check(s->max_lookup_window() == 16 && s->lookup_held(), "the session offers the copies' windows");
        check(s->policy_window() == s->max_window(), "the draft policy does not choose a window that is read as a prompt");
        Counting plain;
        const auto same = make_conversation_session(plain, "none");
        check(same->max_lookup_window() == same->max_window() && same->policy_window() == same->max_window(), "without a width of their own copies are as wide as drafted windows");
        // the copy says 3 where single rows say 0 and a prompt's rows 2
        check(run(c, *s, window(12, 3), -1, false) && c.cuts == 1 && kept == 6 && c.position() == 6 && picks[5] == 0,
              "a copy that ends inside a window: the token behind it comes from single rows");
        float row[4] = {};
        check(s->copy_logits(5, row).ok() && std::abs(row[0] - std::log(0.40f)) < 1e-6f && !s->copy_logits(6, row).ok(), "and that row's logits are the single row's");
        int32_t token = -1;
        const uint32_t not_first = 0b1110;
        check(s->resample_row(5, &not_first, nullptr, token).ok() && token == 1, "a guard that refuses the pick draws from the single row again");
        const int three = 3;
        ModelSession* const self = s.get();
        check(s->decode_kept(&self, &three, 1).ok() && c.position() == 3, "a reply that ends inside the copy keeps fewer rows");
        DecodeRequest d;
        const int32_t one = Copying::sure(2);
        d.tokens = &one, d.n_tokens = 1, d.pos = 3, d.next_token = &token;
        check(s->decode_window(d).ok() && token == Copying::sure(3), "and goes on from there");
    }
    {
        Copying c;
        const auto s = make_conversation_session(c, "none");
        std::vector<float> chances(6 * basalt::kernels::kLogprobStride);
        int32_t token = -1;
        check(run(c, *s, window(12, 3), -1, true) && picks[5] == 0 && s->resample_row(2, nullptr, nullptr, token).ok() && token == Copying::sure(2) &&
                  s->row_logprobs(0, 6, picks, 2, chances.data()).ok(),
              "the rows before it stay for a request that reads them later");
    }
    {
        Copying c;
        const auto s = make_conversation_session(c, "none");
        check(run(c, *s, window(12, 0), -1, false) && c.cuts == 1 && kept == 6 && picks[5] == 0,
              "a pick drawn again that is the copy's token does not bring back the rows behind it");
    }
    {
        Copying c;
        const auto s = make_conversation_session(c, "none");
        check(run(c, *s, window(5, 0), Copying::sure(4), false) && c.cuts == 0 && kept == 5 && c.position() == 5 && picks[4] == Copying::sure(4),
              "a window whose copy goes on is left as it is");
        Copying e;
        const auto t = make_conversation_session(e, "none");
        check(run(e, *t, window(5, 0), -1, false) && e.cuts == 1 && kept == 5 && e.position() == 5 && picks[4] == Copying::sure(4),
              "a window at the copy's end: its last pick comes from a single row too");
        Copying f;
        const auto u = make_conversation_session(f, "none");
        check(run(f, *u, window(6, 0), 1, false) && f.cuts == 1 && kept == 6 && picks[5] == 0,
              "a last pick that is not the copy's next token is drawn again, here to another token");
    }
    // sampled: the draw the row had, on the single row's logits, is what single rows alone draw
    basalt::kernels::SamplerParams p;
    p.top_k = 0, p.top_p = 1.0f;
    int differ = 0, seen[4] = {};
    for (p.counter = 0; p.counter < 400; ++p.counter) {
        Copying c;
        const auto s = make_conversation_session(c, "none");
        if (!run(c, *s, window(12, 3), -1, false, &p)) return check(false, "a sampled copy window");
        if (kept != 6) continue;   // an earlier row's draw left the copy first
        const int32_t wide = picks[5];
        Copying e;
        const auto t = make_conversation_session(e, "none");
        const std::vector<int32_t> w = window(6, 3);
        int32_t alone = -1;
        for (int q = 0; q < 6; ++q) {
            basalt::kernels::SamplerParams one = p;
            one.counter = p.counter + (uint64_t) q;
            DecodeRequest d;
            d.tokens = &w[(size_t) q], d.n_tokens = 1, d.pos = q, d.next_token = &alone, d.sampling = &one;
            if (!t->decode_window(d).ok()) return check(false, "single rows");
        }
        differ += wide != alone;
        ++seen[alone];
    }
    check(differ == 0 && seen[0] > 100 && seen[1] > 80 && seen[2] > 50, "a sampled request draws the token behind a copy as single rows would");
}

static void short_lists() {
    Listing c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens = {3, 14, 15, 92};
    std::vector<int32_t> history;
    for (int i = 0; i < 4 * 6; ++i) history.push_back(i * 7 % Listing::kVocab);
    int32_t picks[2][4] = {};
    std::vector<float> chances[2];
    for (auto& l : chances) l.resize(4 * basalt::kernels::kLogprobStride);
    basalt::kernels::SamplerParams p;
    DecodeRequest d;
    d.tokens = tokens.data();
    d.n_tokens = 4;
    d.sampling = &p;
    int unsure = 0;   // rows a list did not decide
    const auto same = [&](const char* what, bool sure = true) {
        for (const bool finds : {true, false}) {
            c.finds = finds;
            c.whole_rows = c.lists = 0;
            d.pos = c.position();
            d.row_tokens = picks[finds ? 0 : 1];
            if (d.pos + 4 > c.max_context()) s->running_restored(0, nullptr), d.pos = 0;
            check(s->decode_window(d).ok() && (c.whole_rows == (finds ? 0 : 4) || !sure) && c.lists == (finds ? 4 : 0), what);
            if (finds) unsure += c.whole_rows;
            check(s->row_logprobs(0, 4, d.row_tokens, 5, chances[finds ? 0 : 1].data()).ok(), "logprobs of the drawn rows");
        }
        check(std::equal(picks[0], picks[0] + 4, picks[1]), what);
        check(chances[0] == chances[1], "logprobs come from the whole row, however its token was drawn");
    };
    for (uint64_t seed = 0; seed < 200; ++seed) {
        p = {};
        p.seed = seed, p.top_k = 1 + (int) (seed % 40), p.temperature = 0.5f + (float) (seed % 7) * 0.2f;
        d.history = nullptr, d.history_len = 0;
        same("a sampled row takes a short list");
        p.top_k = 0, p.top_p = 0.9f, p.temperature *= 0.5f;
        same("without a top_k too, which takes its sum");
        p.top_k = 1 + (int) (seed % 40), p.top_p = 1.0f, p.temperature *= 2.0f;
        p.penalty_last_n = 5, p.penalty_present = 1.5f, p.penalty_repeat = 1.2f;
        d.history = history.data(), d.history_len = 6;
        same("with penalties too");
        p.greedy = true;
        same("and greedy with penalties");
        std::vector<float> bans(Listing::kVocab, 0.0f);
        for (int v = 0; v < Listing::kVocab; ++v)   // the likeliest tokens of every row, and some others
            if (Listing::value(0, tokens[0], v) > 9.8f || v % 50 == (int) (seed % 50)) bans[(size_t) v] = v % 2 == 0 ? -INFINITY : -100.0f;
        check(s->set_logit_bias(bans.data()).ok(), "a bias that lowers");
        same("greedy, with penalties and bans");
        p.greedy = false;
        same("sampled, with penalties and bans");
        p.penalty_last_n = 0;
        same("sampled, with bans alone");
        p.top_k = 0, p.top_p = 0.9f, p.temperature *= 0.5f;
        same("with bans and without a top_k", false);
        check(s->set_logit_bias(nullptr).ok(), "no bias");
    }
    check(unsure < 200 * 4 / 20, "nearly every row with bans is decided by its list");
    // a bias lifts a token from outside the list, beside penalties, for the requests that bring one
    constexpr int32_t kLifted = 7;
    std::vector<float> lift(Listing::kVocab, 0.0f);
    lift[kLifted] = 100.0f;
    for (const bool greedy : {false, true}) {
        p = {};
        p.greedy = greedy, p.top_k = 3, p.seed = 5, p.penalty_last_n = 5, p.penalty_present = 1.5f;
        s->running_restored(0, nullptr);
        d.pos = 0, d.row_tokens = picks[0];
        d.history = history.data(), d.history_len = 6;
        check(s->slot_logit_bias() && s->set_logit_bias(lift.data()).ok() && s->decode_window(d).ok() &&
                  std::count(picks[0], picks[0] + 4, kLifted) == 4, "a bias lifts a token that no list holds");
        s->running_restored(0, nullptr);
        check(s->set_logit_bias(nullptr).ok() && s->decode_window(d).ok() && std::count(picks[0], picks[0] + 4, kLifted) == 0,
              "the next request draws without it");
    }
    std::vector<float> bias(Listing::kVocab, 0.0f);
    c.finds = true;
    for (int v = 0; v < 150; ++v) bias[(size_t) v] = -INFINITY;
    p = {};
    p.top_k = 3, p.seed = 5;
    for (const int most : {100, (int) Listing::kVocab}) {
        c.most = most;
        s->running_restored(0, nullptr);
        d.pos = 0, d.row_tokens = picks[most == 100];
        c.whole_rows = c.lists = 0;
        check(s->set_logit_bias(bias.data()).ok() && s->decode_window(d).ok() && (most == 100 ? c.whole_rows : c.lists) == 4,
              "more bans than a list holds take the whole row");
    }
    check(std::equal(picks[0], picks[0] + 4, picks[1]) && *std::min_element(picks[0], picks[0] + 4) >= 150, "and give the same tokens");
    check(s->set_logit_bias(nullptr).ok(), "no bias");
    s->running_restored(0, nullptr);
    d.pos = 0;
    check(s->decode_window(d).ok(), "a window with short lists");
    c.whole_rows = c.lists = 0;
    int32_t token = -1;
    check(s->resample_row(1, nullptr, bias.data(), token).ok() && c.whole_rows == 1 && c.lists == 0, "a bias takes the whole row");
}

/// Two layers' cells, two bytes a position each and a pooled row for every four, on two devices.
class Parking final : public Counting {
public:
    std::vector<uint8_t> k[2], v[2], pooled[2];
    bool refuse = false;
    Parking() {
        for (int l = 0; l < 2; ++l)
            for (auto* b : {&k[l], &v[l], &pooled[l]}) b->assign(102, 0);
    }
    void fill(int by) {
        for (int l = 0; l < 2; ++l)
            for (size_t i = 0; i < 102; ++i) k[l][i] = (uint8_t) (i * 3 + by + l), v[l][i] = (uint8_t) (i * 5 + by + l), pooled[l][i] = (uint8_t) (i * 7 + by + l);
    }
    int64_t pooled_cells() const override { return 4; }
    std::vector<ConversationCells> cells(int64_t positions) const override {
        std::vector<ConversationCells> all(2);
        for (int l = 0; l < 2; ++l) {
            ConversationCells& c = all[(size_t) l];
            c.device = l;
            c.shape.cells = (positions + 1) / 2 * 2;
            c.shape.page_size = 2;
            c.shape.heads = c.shape.head_dim = c.shape.idx_dim = 1;
            c.shape.pooled_rows = positions / 4 + 1;
            c.parts[0] = {const_cast<uint8_t*>(k[l].data()), (size_t) c.shape.cells};
            c.parts[1] = {const_cast<uint8_t*>(v[l].data()), (size_t) c.shape.cells};
            c.parts[4] = {const_cast<uint8_t*>(pooled[l].data()), (size_t) c.shape.pooled_rows};
        }
        return all;
    }
    int64_t held = 0;   // positions there is room for
    bool full = false, lacks = false;   // no room: an error, or (lacks) for want of room alone
    bool hold(int64_t positions) override { return !full && (held = positions, true); }
    bool refused() const override { return full && lacks; }
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override {
        if (refuse || device < 0 || device > 1 || (!to_host && (int64_t) bytes > (held + 1) / 2 * 2)) return false;
        std::memcpy(to, from, bytes);
        return true;
    }
};

/// A stored copy handed over a few bytes at a time.
class Pieces final : public basalt::core::ConversationKvRead {
public:
    explicit Pieces(const std::vector<basalt::core::ConversationKvSource>& from) : from_(from) {}
    size_t layers() const override { return from_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return from_[layer].parts[(size_t) part].size; }
    bool read(const basalt::core::ConversationKvSink& sink, std::string&) override {
        for (size_t l = 0; l < from_.size(); ++l)
            for (int p = 0; p < 5; ++p)
                for (uint64_t at = 0; at < bytes(l, p); at += 3) {
                    uint8_t piece[3];
                    const uint64_t n = std::min<uint64_t>(3, bytes(l, p) - at);
                    if (!from_[l].parts[(size_t) p].read(at, piece, n) || !sink(l, p, at, piece, n)) return false;
                }
        return true;
    }

private:
    const std::vector<basalt::core::ConversationKvSource>& from_;
};

/// A conversation's cells leave and come back, whole, cut shorter, and in pieces.
static void parking() {
    Parking c, d;
    const auto s = make_conversation_session(c, "none"), t = make_conversation_session(d, "none");
    std::vector<basalt::core::ConversationKv> kv;
    check(s->streams_cells() && s->disk_row_cells() == 4 && s->cells_bytes(9) == 2 * (10 + 10 + 3), "the cells below a position are counted");
    c.fill(1);
    check(s->save_cells(kv, 9).ok() && kv.size() == 2 && kv[1].k.size() == 10 && kv[1].pooled.size() == 3, "the cells are copied out");
    check(t->restore_cells(kv, 9).ok(), "and into another session");
    const auto same = [&](size_t cells, size_t rows) {
        bool ok = true;
        for (int l = 0; l < 2; ++l) {
            for (size_t i = 0; i < 102; ++i) ok &= d.k[l][i] == (i < cells ? c.k[l][i] : 0) && d.v[l][i] == (i < cells ? c.v[l][i] : 0);
            for (size_t i = 0; i < 102; ++i) ok &= d.pooled[l][i] == (i < rows ? c.pooled[l][i] : 0);
        }
        return ok;
    };
    check(same(10, 3), "each cell lands in its place and none past them");
    d = Parking();
    check(t->restore_cells(kv, 5).ok() && same(6, 2), "a copy gives the cells below a smaller position");
    check(!t->restore_cells(kv, 20).ok() && !t->restore_cells(kv, 101).ok(), "but not above its own");
    auto other = kv;
    other[0].head_dim = 2;
    check(!t->restore_cells(other, 5).ok(), "another layout is refused");
    other = kv, other[0].format = 1;
    check(!t->restore_cells(other, 5).ok(), "and so are cells of another format");
    other = kv;
    other.pop_back();
    check(!t->restore_cells(other, 5).ok(), "and so is another number of layers");
    std::vector<basalt::core::ConversationKvSource> from;
    d = Parking();
    check(s->cells_source(from, 9).ok(), "the cells are read where they are");
    Pieces pieces(from);
    check(t->restore_cells_read(kv, pieces, 9).ok() && same(10, 3), "and taken in pieces");
    check(!t->restore_cells_read(kv, pieces, 5).ok(), "of the position asked for only");
    d.refuse = true;
    check(!t->restore_cells(kv, 9).ok() && !t->restore_cells_read(kv, pieces, 9).ok() && !t->save_cells(kv, 9).ok(), "a failed copy is an error");
    d = Parking();
    d.full = true;
    check(!t->restore_cells(kv, 9).ok() && !t->restore_cells_read(kv, pieces, 9).ok() && same(0, 0), "and so is no room, before anything is copied");
    std::vector<basalt::core::ConversationKv> whole;
    check(s->save_cells(whole, 9).ok() && t->restore_cells(whole, 9).status == Status::Error && t->kv_back(9).status == Status::Error,
          "a runtime that failed is an error for the request too");
    d.lacks = true;
    check(t->restore_cells(whole, 9).status == Status::Refused && same(0, 0),
          "room that is lacking alone refuses the restore: the parked copy stays");
    check(t->kv_back(9).status == Status::Refused, "and refuses a request before its read or a window");
    d.full = false;
    check(t->kv_back(9).ok() && d.held == 9, "which is asked for its positions when there is room");
    Counting none;
    const auto n = make_conversation_session(none, "none");
    check(!n->streams_cells() && n->cells_bytes(9) == 0 && n->save_cells(kv, 9).status == Status::NotImplemented, "a conversation without cells is not parked");
}

/// Its state is its position; a copy set aside is good from the feed after the copy's own.
class Aside final : public Counting {
public:
    bool sets_aside() const override { return true; }
    void aside() override { next_ = true; }
    void aside_state(basalt::core::RunningState& s) const override { s.head.assign(1, (uint8_t) copy_); }
    int aside_copies() const override { return copies; }
    void aside(int copy) override { next_ = true, slot_ = copy; }
    void aside_state(int copy, basalt::core::RunningState& s) const override { s.head.assign(1, (uint8_t) (copies > 1 ? slots_[copy] : copy_)); }
    bool feed(const int32_t* t, int n, bool prompt) override {
        if (position() == fail_at) return false;
        settled = false;
        ready_ = copy_;
        if (!Counting::feed(t, n, prompt)) return false;
        if (next_) copy_ = slots_[slot_] = position(), next_ = false;
        return true;
    }
    int copies = 1;
    bool settle() override { return settled = true, ready_ = copy_, Counting::settle(); }
    bool ready() const { return ready_ == copy_; }
    bool settled = false;
    int64_t fail_at = -1;

private:
    bool next_ = false;
    int slot_ = 0;
    int64_t copy_ = -1, ready_ = -1, slots_[2] = {-1, -1};
};

/// Layers in a chunk, each of which moves its state; it asks between them.
class Layers final : public Counting {
public:
    static constexpr int kLayers = 10;
    void stop_when(std::function<bool()> stop) override { stop_ = std::move(stop); }
    bool feed(const int32_t* t, int n, bool prompt) override {
        for (int l = 0; l < kLayers; ++l) {
            if (prompt && stop_ && stop_()) return why = faulty ? "the second card" : kReadStopped, false;
            state += n;
        }
        return Counting::feed(t, n, prompt);
    }
    bool settle() override { return broken ? (broken = false, why = "the second card", false) : Counting::settle(); }
    bool reset() override { return state = 0, Counting::reset(); }
    void restored(int64_t at) override { state = at * kLayers, Counting::restored(at); }
    const std::string& error() const override { return why; }
    int64_t state = 0;
    std::string why;
    bool broken = false, faulty = false;   // a fault of another card: the next settle() finds it, or a stopped feed() names it

private:
    std::function<bool()> stop_;
};

/// A read that is stopped inside a chunk ends as one stopped at its end, and nothing goes on from the state it left.
static void stopped_reads() {
    const std::vector<int32_t> tokens(30, 1);
    for (const int from : {0, 6}) {
        for (const int after : {0, 1, 7, 15}) {   // questions answered with no
            Layers c;
            const auto s = make_conversation_session(c, "none");
            PrefillRequest r;
            r.tokens = tokens.data(), r.n_tokens = from;
            check(from == 0 || s->prefill_chunk(r).ok(), "a read before it");
            int asked = 0;
            r.pos = from, r.n_tokens = 24;
            r.stop = [&] { return asked++ >= after; };
            check(s->prefill_chunk(r).ok(), "a stopped read is no fault");
            const bool inside = after != 0;   // the first question comes before the chunk; at the second no layer has run, which the session cannot know
            check((c.state != c.position() * Layers::kLayers) == (after > 1), "it ended between two layers, or before its first chunk");
            r.stop = nullptr;
            r.n_tokens = 6;
            if (inside && from > 0) {
                const auto why = s->prefill_chunk(r);
                check(why.status == Status::Error && why.message.find("no checkpoint") != std::string::npos, "nothing goes on from there");
                basalt::core::RunningState st;
                check(!s->running_state(c.position(), true, st).ok() && s->running_state(c.position(), false, st).ok(), "and nothing is kept of it");
                check(s->running_restored(from, nullptr).ok(), "its checkpoint comes back");
            }
            check(s->prefill_chunk(r).ok() && c.position() == from + 6 && c.state == c.position() * Layers::kLayers, "and the next read has the right state");
        }
    }
    {
        Layers two;
        two.broken = true;
        const auto t = make_conversation_session(two, "none");
        int asked = 0;
        PrefillRequest q;
        q.tokens = tokens.data(), q.n_tokens = 24;
        q.stop = [&] { return asked++ >= 7; };
        const auto read = t->prefill_chunk(q);
        check(read.status == Status::Error && read.message == "the second card", "a fault found while a read stops stays one");
        two.faulty = true;   // the feed itself says so
        q.stop = [&] { return asked++ >= 17; };   // inside the second chunk
        asked = 0;
        const auto again = t->prefill_chunk(q);
        q.pos = two.position(), q.stop = nullptr, two.faulty = false;
        check(again.message == "the second card" && q.pos == 3 && !t->prefill_chunk(q).ok(), "and the state is lost then, too");
    }
    {
        Layers once;
        const auto t = make_conversation_session(once, "none");
        int asked = 0;
        PrefillRequest q;
        q.tokens = tokens.data(), q.n_tokens = 24;
        q.stop = [&] { return ++asked == 17; };   // yes inside the second chunk, and never again
        check(t->prefill_chunk(q).ok() && once.position() == 3 && asked == 17, "a yes that is taken back has still ended the read");
        q.pos = 3, q.stop = nullptr;
        check(t->prefill_chunk(q).message.find("no checkpoint") != std::string::npos, "with its state lost");
    }
    Layers c;
    const auto s = make_conversation_session(c, "none");
    PrefillRequest r;
    r.tokens = tokens.data(), r.n_tokens = 6;
    c.why = kReadStopped;   // of an earlier read
    r.kept = [](int64_t) { return false; };
    r.keep = {3};
    r.stop = [] { return false; };
    check(!s->prefill_chunk(r).ok(), "a fault of a read nobody stopped stays one");
}

/// Checkpoints inside a prompt read: at the ends of the chunks that reach their positions, in order, with the state there.
static void checkpoints() {
    Aside c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens(30, 1);
    PrefillRequest r;
    r.tokens = tokens.data();
    r.n_tokens = 30;
    r.keep = {4, 5, 16, 30};
    const std::vector<int64_t> want = {6, 18};
    std::vector<int64_t> got;
    r.kept = [&](int64_t at) {
        basalt::core::RunningState st;
        got.push_back(at);
        return c.ready() && s->running_state(at, true, st).ok() && st.head.size() == 1 && st.head[0] == at;
    };
    check(s->checkpoints_in_read() && s->prefill_chunk(r).ok() && got == want, "each checkpoint inside a read gets its own state");
    check(c.position() == 30, "and the read goes on to its end");
    basalt::core::RunningState st;
    check(!s->running_state(16, true, st).ok(), "the copy is not offered after the read");
    r.pos = 30;
    r.keep = {40};
    r.kept = [](int64_t) { return false; };
    check(!s->prefill_chunk(r).ok(), "one that is not taken ends the read with an error");
    for (const int n : {27, 28, 30}) {   // every end wanted, a copy at every second: the last end inside the read has one
        Aside dense;
        const auto d = make_conversation_session(dense, "none");
        r.pos = 0;
        r.n_tokens = n;
        r.keep = {3, 6, 9, 12, 15, 18, 21, 24, 27};
        got.clear();
        r.kept = [&](int64_t at) { return got.push_back(at), dense.ready(); };
        check(d->prefill_chunk(r).ok() && got == (n == 27 ? std::vector<int64_t>({6, 12, 18, 24}) : std::vector<int64_t>({3, 9, 15, 21, 27})),
              "of ends in a row the last inside the read gets its copy");
    }
    {   // two copies: every end inside the read has one, each with its own state
        Aside two;
        two.copies = 2;
        const auto d = make_conversation_session(two, "none");
        r.pos = 0;
        r.n_tokens = 28;
        r.keep = {3, 6, 9, 12, 15, 18, 21, 24, 27};
        got.clear();
        r.kept = [&](int64_t at) {
            basalt::core::RunningState st;
            got.push_back(at);
            return d->running_state(at, true, st).ok() && st.head.size() == 1 && st.head[0] == at;
        };
        check(d->prefill_chunk(r).ok() && got == std::vector<int64_t>({3, 6, 9, 12, 15, 18, 21, 24, 27}), "with two copies every end in a row gets its own");
    }
    r.n_tokens = 30;
    Aside broken;
    broken.fail_at = 6;
    const auto b = make_conversation_session(broken, "none");
    r.pos = 0;
    r.keep = {4};
    r.kept = [](int64_t) { return true; };
    basalt::core::RunningState now;
    check(!b->prefill_chunk(r).ok() && b->running_state(6, true, now).ok() && now.head.empty(), "a read that failed leaves no copy behind");
    Counting plain;
    const auto t = make_conversation_session(plain, "none");
    r.pos = 0;
    r.keep = {4, 5, 16, 30};
    got.clear();
    r.kept = [&](int64_t at) { return got.push_back(at), plain.position() == at; };
    check(t->prefill_chunk(r).ok() && got == want, "a conversation that sets nothing aside stops at them");
    for (const int rows : {3, 4, 6, 12}) {
        Counting chunked;
        chunked.rows = rows, chunked.apart = 12;
        const auto u = make_conversation_session(chunked, "none");
        r.keep = {4, 13, 20};
        got.clear();
        r.kept = [&](int64_t at) { return got.push_back(at), chunked.position() == at; };
        check(u->prefill_chunk(r).ok() && got == std::vector<int64_t>({12, 24}), "with checkpoint_rows() the chunk size moves no checkpoint");
    }
}

/// Cells for which the memory is refused half way: the copy is given up, not the request.
class Large final : public Counting {
public:
    std::vector<ConversationCells> cells(int64_t) const override {
        ConversationCells l;
        l.parts[0] = {reinterpret_cast<uint8_t*>(16), size_t{1} << 30};
        return {l};
    }
    bool copy_cells(int, void*, const void*, size_t, bool) override { return ++copied > 0; }
    int copied = 0;
};

static void refused_memory() {
    Large c;
    const auto s = make_conversation_session(c, "none");
    std::vector<basalt::core::ConversationKv> kv;
    bool refused = false;
    std::string err;
    bool taken = false;
    {
        const basalt::test::AddressLimit limit(64u << 20);
        if (!limit.set) return;
        taken = basalt::core::copy_where_memory([&] { return s->save_cells(kv, 1).ok(); }, refused, err);
    }
    check(!taken && refused && err == "out of memory" && c.copied == 0, "a copy whose memory is refused is given up");
    kv.clear();
    const int32_t t = 1;
    PrefillRequest r;
    r.tokens = &t;
    r.n_tokens = 1;
    check(s->prefill_chunk(r).ok() && c.position() == 1, "and the session reads on");
}

/// Reads pictures: an encoded picture is two rows of its first byte, and a feed notes which of its positions had a row.
class Seeing : public Counting {
public:
    bool takes_pictures() const override { return true; }
    int32_t picture_token() const override { return 99; }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, basalt::model::ImageGrid& grid) override {
        if (bytes == 0) return false;
        rows.assign(2, (float) data[0]), n_rows = 2, grid = {2, 1};
        return true;
    }
    void pictures_done() override { ++done; }
    void pictures(std::span<const basalt::model::PrefillImageSpan> spans) override { spans_ = spans, ++named; }
    bool feed(const int32_t* t, int n, bool prompt) override {
        for (int i = 0; i < n; ++i)
            for (const auto& sp : spans_)
                if (position() + i >= sp.pos && position() + i < sp.pos + sp.n_rows) seen.push_back({position() + i, t[i], sp.rows[position() + i - sp.pos]});
        return Counting::feed(t, n, prompt);
    }
    struct Row { int64_t at; int32_t token; float value; };
    std::vector<Row> seen;
    int done = 0, named = 0;

private:
    std::span<const basalt::model::PrefillImageSpan> spans_;
};

static void pictures() {
    Counting blind;
    const auto none = make_conversation_session(blind, "none");
    std::vector<float> rows;
    int n = 0;
    basalt::model::ImageGrid grid;
    const uint8_t file[1] = {7};
    check(none->encode_image(file, 1, rows, n, grid).status == Status::NotImplemented, "a runtime without pictures refuses one");
    check(none->prefill_embeddings(rows.data(), 0, 0, grid).status == Status::NotImplemented && !none->reads_patches(), "and its rows, and video");

    Seeing c;
    const auto s = make_conversation_session(c, "none");
    check(s->encode_image(file, 1, rows, n, grid).ok() && n == 2 && grid.nx == 2 && rows[1] == 7.0f, "a picture is encoded by the runtime");
    check(s->encode_image(file, 0, rows, n, grid).message == "counting", "and its failure carries the runtime's reason");
    s->images_done();
    check(c.done == 1, "the runtime hears that the pictures are encoded");
    // a mixed read: text, the picture at 4 and 5 across two feeds of three, text
    const std::vector<int32_t> tokens = {10, 11, 12, 13, 99, 99, 16, 17};
    const float two[2] = {7.0f, 8.0f};
    const basalt::model::PrefillImageSpan span{4, two, 2, {2, 1}};
    PrefillRequest r;
    r.tokens = tokens.data(), r.n_tokens = 8, r.images = &span, r.n_images = 1;
    check(s->prefill_chunk(r).ok() && c.position() == 8, "a read with a picture in it runs");
    check(c.seen.size() == 2 && c.seen[0].at == 4 && c.seen[0].value == 7.0f && c.seen[1].at == 5 && c.seen[1].value == 8.0f && c.seen[1].token == 99,
          "each of the picture's positions finds its row");
    check(c.named == 2, "the pictures are named for the read and no longer after it");
    // the rows alone, at the position after: the runtime's own token stands at them
    c.seen.clear();
    check(s->prefill_embeddings(two, 2, 8, {2, 1}).ok() && c.position() == 10, "a picture's rows are read by themselves");
    check(c.seen.size() == 2 && c.seen[0].at == 8 && c.seen[0].token == 99 && c.seen[1].value == 8.0f, "with the runtime's picture token at them");
}

// What a runtime says of its windows' prices reaches the session, also through a slot's view of it.
void window_prices() {
    struct Priced final : Counting {
        int every_window_to() const override { return 4; }
        int window_shape(double* check, double* rest, int n) const override {
            for (int t = 0; t < std::min(n, 3); ++t) check[t] = 40.0 + t, rest[t] = 8.0;
            return std::min(n, 3);
        }
    } c;
    struct One final : ConversationSlots {
        bool select(int) override { return true; }
    } slots;
    const auto view = conversation_slot(c, slots, 0);
    const auto own = make_conversation_session(c, "none"), slot = make_slot_session(*view, slots, 0, "none");
    for (const ModelSession* s : {own.get(), slot.get()}) {
        double price[8] = {}, rest[8] = {};
        check(s->window_shape(price, rest, 8) == 3 && price[2] == 42.0 && rest[0] == 8.0 && s->every_window_to() == 4,
              s == own.get() ? "a session hands on its runtime's window prices" : "and so does a slot's session");
    }
}

// The times taken at a load, kept in a file for the next one of the same.
void kept_prices() {
    struct Timed final : Counting {
        int feeds = 0;
        bool feed(const int32_t* t, int n, bool prompt) override { return ++feeds, Counting::feed(t, n, prompt); }
    } c;
    const std::string file = basalt::platform::temp_dir() + "/basalt_window_prices_" + std::to_string(basalt::platform::process_id());
    const auto text = [&](const char* mode, const std::string& put) {
        std::string all(4096, '\0');
        std::FILE* f = basalt::platform::open_file_utf8(file, mode);
        if (f == nullptr) return std::string();
        if (put.empty()) all.resize(std::fread(all.data(), 1, all.size(), f));
        else std::fwrite(put.data(), 1, put.size(), f), all = put;
        std::fclose(f);
        return all;
    };
    WindowPrices first, p;
    check(window_prices(c, 4, "", "one", first) && c.feeds > 0 && !first.kept && first.check.size() == 4 && c.position() == 0, "without a file the windows are timed");
    first.check = {10.0, 12.5, 13.0, 20.25}, first.draft = 3.5;
    check(!read_prices(file, "one", 4, p) && write_prices(file, "one", first), "a file is made where there is none");
    c.feeds = 0;
    check(window_prices(c, 4, file, "one", p) && c.feeds == 0 && p.kept && p.check == first.check && p.draft == 3.5, "a second start of the same reads them and feeds nothing");
    check(window_prices(c, 4, file, "two", p) && c.feeds > 0 && p.kept, "another card, limit, placement or program times them again");
    check(read_prices(file, "one", 4, p) && p.check == first.check && read_prices(file, "two", 4, p), "and both stand in the file");
    // what the model learned beside the prices
    int filled = 0, taken = 0;
    const auto learned = [&](std::vector<double>& more, bool read) {
        if (read) return more == std::vector<double>{0.0, 7.25} && ++taken > 0;
        return more = {0.0, 7.25}, ++filled > 0;
    };
    c.feeds = 0;
    check(window_prices(c, 4, file, "two", p, learned) && c.feeds > 0 && filled == 1 && taken == 0, "a line without the model's own numbers is timed again");
    c.feeds = 0;
    check(window_prices(c, 4, file, "two", p, learned) && c.feeds == 0 && filled == 1 && taken == 1 && p.check.size() == 4, "and then has them");
    check(!read_prices(file, "one", 5, p), "a table of other widths is none");
    std::string all = text("rb", "");
    all[all.find("12.5 ")] = '9';
    text("wb", all);
    check(!read_prices(file, "one", 4, p) && read_prices(file, "two", 4, p), "a damaged line is none, the others stay");
    text("wb", all.substr(0, all.size() - 9));
    check(!read_prices(file, "two", 4, p), "nor is one cut short");
    text("wb", "something else\n");
    c.feeds = 0;
    check(window_prices(c, 4, file, "one", p) && c.feeds > 0 && read_prices(file, "one", 4, p), "a file of something else is replaced");
    for (int i = 0; i < kKeptLines; ++i) write_prices(file, "of " + std::to_string(i), first);
    check(!read_prices(file, "one", 4, p) && read_prices(file, "of 0", 4, p) && read_prices(file, "of " + std::to_string(kKeptLines - 1), 4, p), "the oldest makes room");
    basalt::platform::remove_file(file);
    p = {};
    check(window_prices(c, 4, file + "/no/folder", "one", p) && !p.kept && p.check.size() == 4, "where nothing can be written they are timed all the same");
}

int main() {
    window_prices();
    kept_prices();
    pictures();
    refusals();
    copies_end();
    stopped_reads();
    short_lists();
    Counting c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens = {10, 11, 12, 13, 14, 15, 16, 17};
    check(s->prefill_row_logits(), "the session says it hands out logits");
    check(s->info_words().find(" experts_vram_bytes=5 experts_ram_bytes=7 experts_file_bytes=0 trunk_host_bytes=3 ") != std::string::npos,
          "the session says where the weights are");
    for (int from = 0; from <= 8; ++from) {
        std::vector<int> rows;
        bool right = true;
        c.unasked = 0;
        PrefillRequest r;
        r.tokens = tokens.data();
        r.n_tokens = (int) tokens.size();
        r.logits_from = from;
        r.row_logits = [&](int row, std::vector<float>&& l) {
            rows.push_back(row);
            right &= l.size() == 2 && l[0] == (float) row && l[1] == (float) (10 + row);
            return true;
        };
        check(s->prefill_chunk(r).ok() && right, "each row has its own logits");
        bool order = rows.size() == (size_t) (8 - from);
        for (size_t i = 0; i < rows.size(); ++i) order &= rows[i] == from + (int) i;
        check(order, "the rows from logits_from on, once each and in order");
        // chunks of 3, 3 and 2 rows: the conversation refuses the logits of a chunk it was told nobody asks
        check(c.unasked == (from < 3 ? 0 : from < 6 ? 1 : from < 8 ? 2 : 3), "only the chunks that end before logits_from are read without logits");
        check(c.unread() == 0, "the conversation hears how much is read together");
        check(c.fed_as_told && c.coming_.empty(), "and which tokens, until the read ends");
    }
    PrefillRequest r;
    r.tokens = tokens.data();
    r.n_tokens = (int) tokens.size();
    r.row_logits = [](int row, std::vector<float>&&) { return row < 4; };
    check(!s->prefill_chunk(r).ok() && c.coming_.empty(), "a refused row ends the read with an error");
    int fed = 0;
    r.row_logits = nullptr;
    r.progress = [&](int n) { fed = n; };
    r.stop = [&] { return fed > 0; };
    check(s->prefill_chunk(r).ok() && fed == 3 && c.coming_.empty(), "a read that is stopped has no tokens to come");
    c.unasked = 0, r.stop = nullptr;
    check(s->prefill_chunk(r).ok() && c.unasked == 3, "a read that asks no logits says so before each chunk");
    parked_cells();
    shared_start();
    windows();
    redraws();
    parking();
    checkpoints();
    refused_memory();
    std::printf("conversation_session_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
