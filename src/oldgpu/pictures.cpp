// src/oldgpu/pictures.cpp - see pictures.hpp.
#include "oldgpu/pictures.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/cublas_library.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::oldgpu {

namespace {
// a region no smaller than a typical picture's, so that a request's pictures share one
constexpr int kUsualTokens = 1024;
}  // namespace

bool PatchPictures::open(const core::FileRange& section, const char* projector, int width, bool on_card, int threads, std::string& err) {
    if (section.empty() || section.bytes == 0) {
        err = "the pack has no vision tower (section vision/mmproj): attach one with tools/convert/vision_attach.py";
        return false;
    }
    if (!mmproj_.open(section, err, projector)) return false;
    if (mmproj_.hp().proj != width) {
        err = "the vision tower's rows are " + std::to_string(mmproj_.hp().proj) + " wide, the model's " + std::to_string(width);
        return false;
    }
    auto cpu = std::make_unique<vision::CpuEncoder>();
    if (!cpu->init(mmproj_, threads, true, false, err)) return false;
    if (on_card && platform::cublas_library().loaded) {
        auto card = std::make_unique<vision::CudaEncoder>();
        if (!card->stage(mmproj_, true, err) || !card->create(err)) return false;
        card_ = std::move(card);
    }
    cpu_ = std::move(cpu);
    return true;
}

uint64_t PatchPictures::host_bytes() const { return card_ ? card_->weights_bytes() : 0; }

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
    if (!cpu_->encode(patches, canvas, rows)) { err = "the vision encoder failed on the CPU"; return false; }
    log::info("basalt vision", "picture of %d tokens encoded on the CPU in %.0f ms", tokens, ms());
    return true;
}

bool PatchPictures::fit(int tokens, const Room& room, std::string& err) {
    if (!card_ || tokens_ >= tokens) return true;
    done();
    const int want = std::max(tokens, kUsualTokens);
    for (const int n : {want, tokens}) {
        const uint64_t bytes = card_->arena_bytes(n);
        uint8_t* at = bytes > 0 && room ? room(bytes) : nullptr;
        if (at == nullptr) continue;
        if (!card_->attach(at, bytes, n, err)) return false;
        tokens_ = n, borrowed_ = bytes;
        break;
    }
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
    if (!cpu_->encode_padded(img, rows)) { err = "the vision encoder failed on the CPU"; return false; }
    log::info("basalt vision", "picture of %d tokens encoded on the CPU in %.0f ms", cells, ms());
    return true;
}

void PatchPictures::done() {
    if (tokens_ > 0) card_->detach();
    tokens_ = 0;
}

}  // namespace basalt::oldgpu
