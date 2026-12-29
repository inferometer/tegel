// src/oldgpu/pictures.cpp - see pictures.hpp.
#include "oldgpu/pictures.hpp"

#include "oldgpu/picture_products.hpp"

#include "basalt/core/long_work.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::oldgpu {

bool PatchPictures::open(const core::FileRange& section, const char* projector, int width, bool on_card, int threads, std::string& err) {
    if (section.empty() || section.bytes == 0) {
        err = "the pack has no vision tower (section vision/mmproj): attach one with tools/convert/convert.py --mmproj FILE --into PACK";
        return false;
    }
    if (!mmproj_.open(section, err, projector)) return false;
    if (width > 0 && mmproj_.hp().proj != width) {
        err = "the vision tower's rows are " + std::to_string(mmproj_.hp().proj) + " wide, the model's " + std::to_string(width);
        return false;
    }
    threads_ = kernels::cpu::threads_in_quota(threads);   // no more than a CPU quota carries
    if (on_card) {   // the weights page-locked; the card gives nothing before the first picture
        use_picture_products();
        auto card = std::make_unique<vision::CudaEncoder>();
        if (!card->stage(mmproj_, true, err)) return false;
        card_ = std::move(card);
    }
    opened_ = true;
    return true;
}

uint64_t PatchPictures::host_bytes() const { return card_ ? card_->weights_bytes() : 0; }

namespace {
// The CPU encoder's steps for someone who waits (core/long_work.hpp): a layer of a large picture takes seconds, most of them
// in its attention, which says for itself that it goes on (vision/encoder_cpu.cpp). Without a listener the encoder gets no
// tap and runs as it always did.
vision::TapFn cpu_steps() {
    if (!core::long_work_listener()) return {};
    return [](const std::string& name, const float*, size_t) {
        if (name.rfind("layer_out.", 0) == 0) core::long_work();
    };
}
}  // namespace

bool PatchPictures::encode(const std::vector<float>& patches, vision::Size canvas, const Room& room, std::vector<float>& rows, std::string& err) {
    if (!opened()) { err = "started without --vision"; return false; }
    const int merge = mmproj_.hp().merge, cell = mmproj_.hp().patch * merge;
    const int tokens = std::max(1, (canvas.w / cell) * (canvas.h / cell));
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    if (!fit(tokens, room, err)) return false;
    if (tokens_ >= tokens) {
        if (!card_->encode(patches, canvas, rows)) { err = "the vision encoder failed: " + card_->last_error(); return false; }
        log::info("basalt vision", "picture of %d tokens encoded on the card in %.0f ms, %.0f MiB borrowed", tokens, ms(), (double) borrowed_ / 1048576.0);
        return true;
    }
    borrowed_ = 0;
    if (!on_cpu(tokens, room, err)) return false;
    if (!cpu_->encode(patches, canvas, rows, cpu_steps())) { err = "the vision encoder failed on the CPU"; return false; }
    log::info("basalt vision", "picture of %d tokens encoded on the CPU in %.0f ms", tokens, ms());
    return true;
}

bool PatchPictures::fit(int tokens, const Room& room, std::string& err) {
    if (!card_ || tokens_ >= tokens) return true;
    done();   // a region for this picture; a smaller one before it goes back first
    if (!card_->create(err)) return false;
    const uint64_t bytes = card_->arena_bytes(tokens);
    uint8_t* at = bytes > 0 && room ? room(bytes) : nullptr;
    if (at != nullptr) {
        if (!card_->attach(at, bytes, tokens, err)) return false;
        tokens_ = tokens, borrowed_ = bytes;
    }
    return true;
}

bool PatchPictures::on_cpu(int tokens, const Room& room, std::string& err) {
    if (card_ && room)   // said before the wait: the CPU takes seconds for a small picture and minutes for one of thousands of tokens
        log::warn("basalt vision", "no room on the card for a picture of %d tokens (%.0f MiB): the CPU encodes it, which is far slower", tokens,
                  (double) card_->arena_bytes(tokens) / 1048576.0);
    if (cpu_) return true;
    auto cpu = std::make_unique<vision::CpuEncoder>();
    if (!cpu->init(mmproj_, threads_, true, false, err)) return false;
    cpu_ = std::move(cpu);
    return true;
}

bool PatchPictures::encode_padded(const vision::Image& img, int cells, const Room& room, std::vector<float>& rows, std::string& err) {
    if (!opened()) { err = "started without --vision"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    if (!fit(cells, room, err)) return false;
    if (tokens_ >= cells) {
        if (!card_->encode_padded(img, rows)) { err = "the vision encoder failed: " + card_->last_error(); return false; }
        log::info("basalt vision", "picture of %d tokens encoded on the card in %.0f ms, %.0f MiB borrowed", cells, ms(), (double) borrowed_ / 1048576.0);
        return true;
    }
    borrowed_ = 0;
    if (!on_cpu(cells, room, err)) return false;
    if (!cpu_->encode_padded(img, rows, cpu_steps())) { err = "the vision encoder failed on the CPU"; return false; }
    log::info("basalt vision", "picture of %d tokens encoded on the CPU in %.0f ms", cells, ms());
    return true;
}

int PatchPictures::most_tokens(uint64_t room, int cap) const {
    int lo = 0, hi = card_ ? cap : 0;   // the region grows with the rows
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (card_->arena_bytes(mid) <= room) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

void PatchPictures::done() {
    if (tokens_ > 0) card_->detach();
    tokens_ = 0;
}

}  // namespace basalt::oldgpu
