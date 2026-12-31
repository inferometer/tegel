// tests/oldgpu/fake_stage.hpp - a stage without a card for the tests of src/oldgpu/staged.hpp: its "layers" are host
// arithmetic whose result shows every row's position, the state before it and the arithmetic it was fed with.
#pragma once

#include "oldgpu/staged.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::oldgpu::test {

inline constexpr int kWidth = 4;

/// Layers [first, last): row = row * 3 + layer + position + state, state += token sum. Rounded rows add 1000 once a stage.
class FakeStage {
public:
    using Rows = Feed;
    static constexpr bool kKnowsUnread = true;
    static constexpr int kFewRows = 64;
    struct Setup {
        int device = 0, helper = -1, first = 0, last = 0, chunk = 0;
        int64_t context = 0, kv_room = 0;      ///< positions the cache holds before hold_kv
        uint64_t free = 0, per_row = 0, fixed = 0, per_position = 0;
    };
    bool open(const Setup& s, std::string&) { return s_ = s, held_ = s.kv_room, true; }
    bool reset(std::string&) { return state_ = 0, before_.clear(), true; }
    void stop_when(const std::function<bool()>& stop) { stop_ = stop; }
    bool embed(const int32_t* tokens, int rows, int64_t, std::string&) {
        x_.assign(static_cast<size_t>(rows) * kWidth, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < kWidth; ++i) x_[static_cast<size_t>(r) * kWidth + i] = static_cast<float>(tokens[r] + i);
        return true;
    }
    bool take_rows(const float* in, int rows, std::string&) { return x_.assign(in, in + static_cast<size_t>(rows) * kWidth), true; }
    bool give_rows(float* host, int rows, std::string&) { return std::copy(x_.begin(), x_.begin() + static_cast<size_t>(rows) * kWidth, host), true; }
    bool forward(int rows, int64_t pos0, Feed how, std::string& err) {
        if (stop_ && stop_()) return err = model::kReadStopped, false;
        if (pos0 + rows > held_) return err = "cells beyond the held ones", false;
        before_.assign(1, state_);
        for (int r = 0; r < rows; ++r) {
            float* x = x_.data() + static_cast<size_t>(r) * kWidth;
            for (int l = s_.first; l < s_.last; ++l)
                for (int i = 0; i < kWidth; ++i) x[i] = x[i] * 3.0f + static_cast<float>(l) + static_cast<float>((pos0 + r) % 7) + static_cast<float>(state_ % 5);
            if (how == Feed::long_prompt || how == Feed::long_unread) x[0] += 1000.0f;
            state_ += static_cast<int64_t>(x[1]) % 11;
            before_.push_back(state_);
            ++hows[static_cast<int>(how)];
        }
        rows_ = rows;
        return true;
    }
    bool drain(std::string&) { return true; }
    bool keep(int kept, std::string&) { return state_ = before_[static_cast<size_t>(kept)], true; }
    bool logits(int row, HeadPart*, float* host, std::string&) { return std::copy_n(x_.data() + static_cast<size_t>(row) * kWidth, kWidth, host), true; }
    bool shortlist(int, HeadPart*, int, float, model::ShortList& out, std::string&) { return out = {}, true; }
    void running_state(std::vector<core::DeviceRegion>& r) const { r.push_back({reinterpret_cast<uint8_t*>(const_cast<int64_t*>(&state_)), sizeof state_}); }
    core::LeavingState* leaving() const { return reinterpret_cast<core::LeavingState*>(const_cast<int64_t*>(&state_)); }   // a name, never used
    void* stream() const { return nullptr; }
    int device() const { return s_.device; }
    uint64_t kv_bytes() const { return static_cast<uint64_t>(held_) * 8; }
    ExpertTally tally() const { return {3, 12, 5, 10, 300, 200, 100, {{s_.device, 3, 300}}}; }
    bool moves_kv(int64_t positions, bool) const { return positions > held_; }
    bool hold_kv(int64_t positions, bool, bool& refused, std::string& err) {
        if (refuse_room || positions > s_.context) return refused = true, err = "no room", false;
        return held_ = positions, ++holds, true;
    }
    bool copy_cells(void*, const void*, size_t, bool) const { return true; }

    int64_t state_ = 0;
    int hows[4] = {0, 0, 0, 0}, holds = 0;
    bool refuse_room = false;   ///< hold_kv() has none

private:
    Setup s_;
    int64_t held_ = 0;
    int rows_ = 0;
    std::vector<float> x_;
    std::vector<int64_t> before_;
    std::function<bool()> stop_;
};
static_assert(StageOfLayers<FakeStage>);

}  // namespace basalt::oldgpu::test
