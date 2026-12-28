// src/oldgpu/ram_experts.cpp - see ram_experts.hpp.
#include "oldgpu/ram_experts.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/pages_ahead.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <semaphore>
#include <stop_token>
#include <thread>
#include <utility>

namespace basalt::oldgpu {

bool RamExperts::open(const Setup& s, std::string& err) {
    close();
    uint64_t want = places_.open(s.bytes, s.n_expert, s.order, s.room, s.spares);
    if (want == 0) return true;
    // no huge pages: locking them can take ten times as long while the kernel gathers them, and reading them is hardly faster
    if (!ram_.allocate(want, true, false, false)) {
        pin_.refused = "the system refused the memory";
        places_ = {};
        return true;
    }
    bool placed = false;
    if (!ram_.allocation_pinned()) {
        const uint64_t all = core::ram_padded(want);
        // CUDA copies nothing that crosses from one locked slice into the next, so each starts with an expert
        const auto lock = [&](const std::function<void(uint64_t)>& slice_done = {}) {
            constexpr uint64_t kSlice = uint64_t{256} << 20;
            const std::vector<uint64_t> cuts = core::ram_pin_slices(places_.starts(), core::ram_padded(want), platform::system_page_size(), kSlice);
            pin_ = core::pin_ram(ram_.data(), cuts.back(), 0, cuts, false, nullptr, slice_done);
            return pin_.registered_bytes >= want;
        };
        bool locked = false;
        // the driver locks on one thread, for about as long as the drive reads the same bytes: both at once, except under
        // Windows' driver, which is likely to refuse a part
        if (platform::gpu_memory_pages()) {
            locked = lock();
        } else {
            // A slice is read into once the driver is through with it. Memory that a read touches first may have to be moved before
            // it can be locked, which fails for huge pages that a read is writing into.
            std::mutex mu;
            std::condition_variable_any more;
            uint64_t through = 0;
            std::binary_semaphore begun{0};
            std::once_flag once;
            const auto go = [&] { std::call_once(once, [&] { begun.release(); }); };
            std::jthread reader([&](std::stop_token stop) {
                try {
                    placed = read(s, err, go, [&](const uint8_t* end) {
                        std::unique_lock lk(mu);
                        return more.wait(lk, stop, [&] { return ram_.data() + through >= end; });
                    });
                } catch (const std::exception& e) {
                    err = std::string("reading the experts: ") + e.what();
                }
                go();
            });
            begun.acquire();   // the reader has mapped its buffers: each would have to wait for a slice
            {
                const core::PagesAhead pages({{ram_.data(), core::ram_padded(want)}});
                locked = lock([&](uint64_t end) {
                    { std::lock_guard lk(mu); through = end; }
                    more.notify_all();
                });
            }
            if (!locked) reader.request_stop();
            reader.join();
            if (locked && !placed) return false;
            if (!locked) placed = false, err.clear();
        }
        for (std::string why; !locked; pin_.refused = why) {
            why = pin_.refused;
            want = s.whole ? 0 : places_.open(s.bytes, s.n_expert, s.order, pin_.registered_bytes, s.spares);
            if (want == 0) {
                close();
                pin_.refused = why;
                return true;
            }
            core::unpin_ram(ram_.data(), pin_);   // the experts moved, and the slices with them
            locked = lock();
        }
        // the refused attempt may have backed the rest with memory, which the file's cache needs now
        if (const uint64_t rest = all - core::ram_padded(want); rest > 0) platform::drop_mapped_view(ram_.data() + core::ram_padded(want), rest, 0, rest);
    }
    bytes_ = want;
    return placed || read(s, err);
}

bool RamExperts::read(const Setup& s, std::string& err, std::function<void()> begun, std::function<bool(const uint8_t*)> may_write) const {
    core::LoadPlan plan;
    plan.watch(std::move(begun), std::move(may_write));
    const int file = plan.file(s.file.path);
    for (const auto& [layer, expert] : places_.started()) {
        core::LoadItem item;
        item.file = file;
        item.bytes = s.bytes[static_cast<size_t>(layer)];
        item.off = s.file.offset + s.at[static_cast<size_t>(layer)] + static_cast<uint64_t>(expert) * item.bytes;
        item.host = in_ram(places_.at(layer, expert));
        plan.add(item);   // neighbours in the file are neighbours here, so whole runs are read at once
    }
    return core::Loader().run(plan, err);
}

void RamExperts::close() {
    if (ram_.data() != nullptr && !ram_.allocation_pinned()) core::unpin_ram(ram_.data(), pin_);
    ram_.reset();
    pin_ = {};
    places_ = {};
    bytes_ = 0;
}

}  // namespace basalt::oldgpu
