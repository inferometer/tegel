// tests/oldgpu/ram_experts_test.cpp - the experts held in RAM when the system refuses the memory, or the driver locks all, a
// part or none of it (host only: the allocation, the pin and the file reads are this file's own).
#include "oldgpu/ram_experts.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

namespace {
bool memory = true;               // what the system gives
uint64_t lockable = ~uint64_t{0}; // what the driver locks at most
uint64_t bytes_read = 0, given_back = 0;
bool windows = false;             // its driver is asked before anything is read
std::atomic<const uint8_t*> through{nullptr};   // the driver, in the first run
enum class Reads { Fine, Fail, Throw } reads = Reads::Fine;
int runs = 0;
int failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++failed;
}
uint8_t byte_of(uint64_t at) { return static_cast<uint8_t>(at * 31 + (at >> 9)); }   // the file's
}  // namespace

namespace basalt::core {
RamAllocation::~RamAllocation() { reset(); }
bool RamAllocation::allocate(uint64_t bytes, bool, bool, bool) {
    if (!memory) return false;
    data_ = static_cast<uint8_t*>(std::malloc(ram_padded(bytes)));
    bytes_ = bytes, capacity_ = ram_padded(bytes);
    return data_ != nullptr;
}
void RamAllocation::reset() {
    std::free(data_);
    data_ = nullptr, bytes_ = capacity_ = 0;
}
uint64_t ram_padded(uint64_t bytes) { return (bytes + 4095) / 4096 * 4096; }
std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t>, uint64_t end, uint64_t, uint64_t) {
    std::vector<uint64_t> cuts;
    for (uint64_t at = 0; at < end; at += 3 * 4096) cuts.push_back(at);
    cuts.push_back(end);
    return cuts;
}
RamPin pin_ram(void* base, uint64_t bytes, uint64_t, const std::vector<uint64_t>& cuts, bool, const uint8_t**, const std::function<void(uint64_t)>& slice_done) {
    RamPin p;
    for (size_t i = 1; slice_done && i < cuts.size() && cuts[i] <= lockable; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        through = static_cast<uint8_t*>(base) + cuts[i];
        slice_done(cuts[i]);
    }
    p.registered_bytes = std::min(bytes, lockable);
    if (p.registered_bytes < bytes) p.refused = "out of memory";
    return p;
}
void unpin_ram(void*, const RamPin&) {}
struct Loader::Impl {};
Loader::Loader(int) {}
Loader::~Loader() = default;
int LoadPlan::file(const std::string&) { return 0; }
void LoadPlan::add(LoadItem item) { items_.push_back(std::move(item)); }
bool Loader::run(const LoadPlan& plan, std::string& err) {
    plan.begin_reads();
    const bool beside = ++runs == 1 && !windows;
    if (reads == Reads::Throw) throw std::bad_alloc();
    if (reads == Reads::Fail) return err = "short read", false;
    for (const LoadItem& i : plan.items()) {
        if (!plan.may_write(i.host + i.bytes)) return err = "stopped", false;
        check(!beside || i.host + i.bytes <= through, "nothing is read into memory the driver is not through with");
        for (uint64_t b = 0; b < i.bytes; ++b) i.host[b] = byte_of(i.off + b);
    }
    for (const LoadItem& i : plan.items()) bytes_read += i.bytes;   // of a run that is not stopped
    return true;
}
}  // namespace basalt::core
bool basalt::platform::drop_mapped_view(const void*, uint64_t, uint64_t, uint64_t bytes) { return given_back += bytes, true; }
uint64_t basalt::platform::system_page_size() { return 4096; }
bool basalt::platform::fault_in(void*, uint64_t) { return true; }
bool basalt::platform::gpu_memory_pages() { return windows; }

int main() {
    using basalt::oldgpu::RamExperts;
    constexpr uint64_t kSmall = 4096, kLarge = 8192, kStart = 100;   // the experts start in the middle of the file
    RamExperts::Setup s;
    s.file = basalt::core::FileRange("pack", kStart, 0);
    s.at = {0, 4 * kSmall}, s.bytes = {kSmall, kLarge}, s.n_expert = 4;
    s.order = {{1, 2}, {0, 1}, {1, 0}, {0, 3}, {0, 0}, {0, 2}, {1, 1}, {1, 3}};
    s.room = 1 << 20, s.spares = 1;
    const uint64_t all = 4 * (kSmall + kLarge), spares = kSmall + kLarge;
    const auto open = [&](bool given, uint64_t locked, bool whole) {
        memory = given, lockable = locked, bytes_read = given_back = 0, runs = 0, s.whole = whole;
        auto r = std::make_unique<RamExperts>();
        std::string err;
        check(r->open(s, err) && err.empty(), "a refusal is no failure");
        return r;
    };
    const auto right = [&](const RamExperts& r, int layer, int e) {
        const uint8_t* at = r.find(layer, e);
        const uint64_t from = kStart + s.at[static_cast<size_t>(layer)] + static_cast<uint64_t>(e) * s.bytes[static_cast<size_t>(layer)];
        for (uint64_t b = 0; at != nullptr && b < s.bytes[static_cast<size_t>(layer)]; ++b)
            if (at[b] != byte_of(from + b)) return false;
        return at != nullptr;
    };
    // an expert is admitted to a card, which empties its place, and another comes back, as a prompt does without asking
    const auto change = [&](RamExperts& r) {
        for (const auto& [l, e] : s.order) {
            r.leave(l, e);
            if (r.find(l, e) != nullptr || r.room_of(l, e) != 0) return false;
        }
        return true;
    };
    const auto nobody = [&](RamExperts& r) {
        return r.bytes() == 0 && r.started() == 0 && bytes_read == 0 && !r.refused().empty() && change(r) && r.empty() == 0 && r.enter(0, 1) == nullptr &&
               r.hand_over({0, 1}, {0, 2}) == nullptr;
    };

    for (const bool asks : {false, true}) {
        windows = asks;
        const auto full = open(true, ~uint64_t{0}, false);
        check(full->bytes() == all + spares && full->refused().empty() && bytes_read == all && given_back == 0 && right(*full, 0, 0) && right(*full, 1, 3), "room for all holds all, each its own bytes");
        check(change(*full) && full->empty() == 10 && full->enter(1, 1) != nullptr, "their places go on to others");

        for (const bool whole : {false, true}) {
            check(nobody(*open(false, ~uint64_t{0}, whole)), "memory refused: nobody is held, and experts change sides without a place");
            check(nobody(*open(true, 0, whole)), "nothing locked: the same");
            check(nobody(*open(true, spares + kSmall, whole)), "less than one expert and the spares: the same");
        }
        const auto part = open(true, spares + kLarge + kSmall + 100, false);
        check(part->started() == 2 && right(*part, 1, 2) && right(*part, 0, 1) && part->find(1, 0) == nullptr && !part->refused().empty(), "a part locked holds the first of the order");
        check(bytes_read == kLarge + kSmall && part->bytes() == spares + kLarge + kSmall, "and reads no others");
        check(given_back == all + spares - part->bytes(), "what the driver refused goes back to the system");
        check(change(*part) && part->empty() == 4, "whose places change hands");
        check(nobody(*open(true, spares + kLarge + kSmall + 100, true)), "all or nobody: a part is nobody");
    }
    memory = true, lockable = ~uint64_t{0}, windows = false;
    for (const Reads how : {Reads::Fail, Reads::Throw}) {
        reads = how, runs = 0;
        RamExperts r;
        std::string err;
        check(!r.open(s, err) && !err.empty(), "a read that fails beside the driver is an error with a message");
    }

    RamExperts never;
    check(change(never) && never.enter(0, 0) == nullptr && never.hand_over({0, 0}, {0, 1}) == nullptr, "nobody has a place before open()");
    if (failed == 0) std::printf("ram_experts_test: ok\n");
    return failed == 0 ? 0 : 1;
}
