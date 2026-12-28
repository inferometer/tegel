// src/models/inkling2/oldgpu/pictures_limit_test.cpp - a card whose experts lend the picture encoder less than the largest
// picture asks for, as the old-card runtime meets it (Model::note_picture_limit, encode_picture): the most cells that fit
// the room, a larger picture scaled to them as the release scales one over its own limit, and its rows from the card
// against the CPU's. inkling2_pictures_limit_test MMPROJ.gguf [CELLS the room is sized for, default 256]
#include "models/inkling2/vision.hpp"
#include "oldgpu/pictures.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    using namespace basalt::models::inkling2;
    if (argc < 2) {
        std::fprintf(stderr, "usage: inkling2_pictures_limit_test MMPROJ.gguf [CELLS]\n");
        return 2;
    }
    const int sized = argc > 2 ? std::atoi(argv[2]) : 256;
    int failures = 0;
    const auto expect = [&](bool ok, const std::string& what) {
        std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        failures += !ok;
    };
    std::string err;
    basalt::oldgpu::PatchPictures pictures;
    const basalt::core::FileRange file(argv[1], 0, std::filesystem::file_size(argv[1]));
    if (!pictures.open(file, "inkling2v", 0, true, static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2)), err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    // the room a card has: what a picture of `sized` cells asks for, and a little that is of no use
    const uint64_t room = pictures.card_bytes(sized) + 4096;
    const int most = pictures.most_tokens(room, kMaxCells);
    expect(most >= sized && most < kMaxCells && pictures.card_bytes(most) <= room && pictures.card_bytes(most + 1) > room,
           "room of " + std::to_string(room >> 20) + " MiB: the limit is " + std::to_string(most) + " cells");
    expect(pictures.most_tokens(pictures.card_bytes(kMaxCells), kMaxCells) == kMaxCells && pictures.most_tokens(0, kMaxCells) == 0,
           "the largest picture's room gives the release's limit (" + std::to_string(pictures.card_bytes(kMaxCells) >> 20) + " MiB), no room none");
    // a picture of 1,600 x 1,200 pixels, 1,200 cells: stripes, a disc and a gradient
    basalt::vision::Image img;
    img.w = 1600, img.h = 1200;
    img.rgb.resize(static_cast<size_t>(img.w) * img.h * 3);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) {
            uint8_t* p = &img.rgb[(static_cast<size_t>(y) * img.w + x) * 3];
            const int dx = x - img.w / 2, dy = y - img.h / 3;
            const bool disc = dx * dx + dy * dy < img.h * img.h / 16;
            p[0] = disc ? 220 : static_cast<uint8_t>(255 * x / img.w);
            p[1] = (x / 60 + y / 100) % 2 ? 40 : static_cast<uint8_t>(255 * y / img.h);
            p[2] = disc ? 30 : static_cast<uint8_t>((x * 7 + y * 13) % 256);
        }
    ImagePlan plan;
    bool ok = plan_image(img.w, img.h, plan, err) && plan.cells() == 1200 && !plan.scaled;
    ok = ok && plan_image(img.w, img.h, plan, err, most);
    expect(ok && plan.scaled && plan.cells() <= most && plan.cells() > most * 8 / 10 && plan.cols > plan.rows,
           "1600 x 1200 (1200 cells) is planned at " + std::to_string(plan.w) + " x " + std::to_string(plan.h) + " (" + std::to_string(plan.cells()) + " cells)");
    const basalt::vision::Image scaled = encoder_input(img, {}, plan);
    expect(scaled.w == plan.w && scaled.h == plan.h, "the encoder's picture has the plan's size");
    void* region = nullptr;
    bool refused = false;
    const auto lend = [&](uint64_t bytes) -> uint8_t* {
        if (bytes > room) { refused = true; return nullptr; }   // as RoutedExperts::lend_pictures
        if (region == nullptr && cudaMalloc(&region, room) != cudaSuccess) region = nullptr;
        return static_cast<uint8_t*>(region);
    };
    std::vector<float> card, cpu;
    ok = pictures.encode_padded(scaled, plan.cells(), lend, card, err);
    expect(ok && pictures.borrowed() > 0 && pictures.borrowed() <= room && !refused, "the scaled picture is encoded on the card within the room" + (err.empty() ? "" : " (" + err + ")"));
    pictures.done();
    // the picture at its own size does not fit: the room refuses it (the runtime never asks: it scales first)
    refused = false;
    const uint64_t whole = pictures.card_bytes(1200);
    expect(whole > room, "the picture at its own size would ask for " + std::to_string(whole >> 20) + " MiB");
    cudaFree(region);
    ok = pictures.encode_padded(scaled, plan.cells(), {}, cpu, err) && cpu.size() == card.size() && !card.empty();
    double diff2 = 0.0, norm2 = 0.0;
    bool finite = true;
    for (size_t i = 0; ok && i < card.size(); ++i) {
        finite = finite && std::isfinite(card[i]);
        diff2 += static_cast<double>(card[i] - cpu[i]) * (card[i] - cpu[i]);
        norm2 += static_cast<double>(cpu[i]) * cpu[i];
    }
    const double rel = norm2 > 0.0 ? std::sqrt(diff2 / norm2) : 1.0;
    char line[160];
    std::snprintf(line, sizeof line, "card against CPU on the scaled picture: %zu values, relative difference %.3g (at most 0.02)", card.size(), rel);
    expect(ok && finite && rel < 2e-2, line);
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}
