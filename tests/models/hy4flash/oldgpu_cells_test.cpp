// tests/models/hy4flash/oldgpu_cells_test.cpp - Hy4.1-flash's chats leave the cards and come back at any position: the
// indexer's keys, one for four positions, are those of a chat that never left.
#include "model/conversation_session.hpp"
#include "models/hy4flash/oldgpu/layer_cells.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt;
using models::hy4flash::Geometry;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

namespace {

constexpr int64_t kCells = 64;
constexpr size_t kRow = 4;
Geometry geometry() {
    Geometry g;
    g.kv_lora = 1, g.rope_dim = 1, g.idx_dim = 8, g.idx_pool = 4;
    return g;
}

/// One sparse layer in host memory: a row a position, and a group's key when its last position is fed, as Stage::attention() does.
class Chat final : public model::Conversation {
public:
    Geometry g = geometry();
    std::vector<uint8_t> kv = std::vector<uint8_t>(kCells * kRow, 0), keys = std::vector<uint8_t>(kCells / 4 * 16, 0);

    /// Another chat had the memory meanwhile.
    void overwrite(uint8_t by) { std::fill(kv.begin(), kv.end(), by), std::fill(keys.begin(), keys.end(), by), at_ = 0; }
    /// Rows and closed groups' keys below position().
    bool same(const Chat& o) const {
        return at_ == o.at_ && std::memcmp(kv.data(), o.kv.data(), static_cast<size_t>(at_) * kRow) == 0 &&
               std::memcmp(keys.data(), o.keys.data(), static_cast<size_t>(at_ / g.idx_pool) * models::hy4flash::oldgpu::key_bytes(g)) == 0;
    }
    void run(int n) {
        for (; n > 0; --n, ++at_) {
            for (size_t b = 0; b < kRow; ++b) kv[static_cast<size_t>(at_) * kRow + b] = static_cast<uint8_t>(at_ * 7 + static_cast<int64_t>(b) + 1);
            if (at_ % g.idx_pool != g.idx_pool - 1) continue;
            const size_t bytes = models::hy4flash::oldgpu::key_bytes(g);
            for (size_t b = 0; b < bytes; ++b) keys[static_cast<size_t>(at_ / g.idx_pool) * bytes + b] = static_cast<uint8_t>(at_ * 5 + static_cast<int64_t>(b) + 3);
        }
    }

    std::vector<model::ConversationCells> cells(int64_t positions) const override {
        return {models::hy4flash::oldgpu::layer_cells(g, 0, positions, const_cast<uint8_t*>(kv.data()), kRow, const_cast<uint8_t*>(keys.data()), false)};
    }
    int64_t pooled_cells() const override { return g.idx_pool; }
    bool copy_cells(int, void* to, const void* from, size_t bytes, bool) override { return std::memcpy(to, from, bytes), true; }

    int64_t vocab() const override { return 2; }
    int64_t max_context() const override { return kCells; }
    int64_t position() const override { return at_; }
    bool reset() override { return at_ = 0, true; }
    int feed_rows() const override { return 4; }
    bool feed(const int32_t*, int n, bool) override { return run(n), true; }
    bool settle() override { return true; }
    bool logits(int, std::vector<float>& out) override { return out.assign(2, 0.0f), true; }
    void running_state(core::RunningState&) const override {}
    void restored(int64_t position) override { at_ = position; }
    model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<model::ModelSession::CardKv> card_kv() const override { return {}; }
    model::WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return error_; }

private:
    int64_t at_ = 0;
    std::string error_;
};

/// Parked at `first`, brought back, read on to `then`, parked again into the buffers it came from, and brought back once more.
bool parked_twice(int first, int then) {
    Chat never, chat;
    const auto s = model::make_conversation_session(chat, "none");
    never.run(then);
    chat.overwrite(0xee);
    chat.run(first);
    core::ConversationKvReuse back;
    if (!s->save_cells(back.kv, first).ok()) return false;
    chat.overwrite(0xdd);
    if (!s->restore_cells(back.kv, first).ok()) return false;
    chat.restored(first);
    back.captured_tokens = back.unchanged_tokens = first;
    chat.run(then - first);
    std::vector<core::ConversationKv> again;
    size_t reused = 0;
    if (!s->save_reusing_cells(again, then, back, &reused).ok() || (first >= 4 && reused == 0)) return false;
    chat.overwrite(0xcc);
    if (!s->restore_cells(again, then).ok()) return false;
    chat.restored(then);
    return chat.same(never);
}

/// Another branch is read from `from` on, and the chat's own cells come back.
bool put_aside(int from, int whole) {
    Chat never, chat;
    const auto s = model::make_conversation_session(chat, "none");
    never.run(whole), chat.run(whole);
    if (!s->put_cells_aside(from, whole).ok()) return false;
    std::fill(chat.kv.begin() + from * static_cast<int>(kRow), chat.kv.end(), 0xbb);
    std::fill(chat.keys.begin() + from / 4 * 16, chat.keys.end(), 0xbb);   // the group `from` lies in is pooled again
    return s->cells_from_aside().ok() && chat.same(never);
}

}  // namespace

int main() {
    for (int first = 20; first < 24; ++first) {
        bool twice = true, aside = true;
        for (int then = first + 1; then <= first + 9; ++then) twice &= parked_twice(first, then), aside &= put_aside(first, then);
        check(twice, "parked at 4n+" + std::to_string(first % 4) + ", read on and parked again: rows and keys as if it had stayed");
        check(aside, "put aside from 4n+" + std::to_string(first % 4) + " and brought back: the same");
    }
    const Chat c;
    const model::ConversationCells l = c.cells(21)[0];
    check(l.shape.pooled_rows == 6 && l.shape.idx_dim == 8 && l.parts[4].bytes == 6 * 16 && l.parts[1].bytes == 0, "six keys, the open group's with them, in the pooled part");
    std::printf(failures ? "FAILED\n" : "passed\n");
    return failures != 0;
}
