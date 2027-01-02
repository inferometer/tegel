// tests/oldgpu/pictures_parity.cpp - a drawn picture's rows from the card encoder (Tegel's products, no cuBLAS) against the
// CPU encoder's, with a tower's projector file: oldgpu_pictures_parity MMPROJ.gguf [TOKENS ...] (default 256 and 1024).
// Qwen's tower also takes WxH in cells (16x32): a grid that is not square.
// Qwen's tower, or the class-token tower of Inkling 2 (a picture at its own size; above 2,048 cells the card alone,
// unless the size is written with a c after it: 4096c).
// Prints both times; a row may differ by the rounding of the products' sums.
#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"
#include "oldgpu/pictures.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {
// stripes, a disc and a gradient: edges and flat areas
basalt::vision::Image drawn(int side) {
    basalt::vision::Image img;
    img.w = img.h = side;
    img.rgb.resize(static_cast<size_t>(side) * side * 3);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            uint8_t* p = &img.rgb[(static_cast<size_t>(y) * side + x) * 3];
            const int dx = x - side / 2, dy = y - side / 3;
            const bool disc = dx * dx + dy * dy < side * side / 16;
            p[0] = disc ? 220 : static_cast<uint8_t>(255 * x / side);
            p[1] = (x / 24 + y / 40) % 2 ? 40 : static_cast<uint8_t>(255 * y / side);
            p[2] = disc ? 30 : static_cast<uint8_t>((x * 7 + y * 13) % 256);
        }
    return img;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: oldgpu_pictures_parity MMPROJ.gguf [TOKENS | WxH | TOKENSc | PICTURE.png ...]\n");
        return 2;
    }
    std::vector<int> sizes;
    for (int i = 2; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {256, 1024};
    std::string err;
    basalt::oldgpu::PatchPictures pictures;
    const basalt::core::FileRange file(argv[1], 0, std::filesystem::file_size(argv[1]));
    const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2));
    int failures = 0;
    if (!pictures.open(file, "qwen3vl_merger", 0, true, threads, err)) {
        // the class-token tower (Inkling 2's): a picture at its own size, cells of 40 pixels
        std::string other;
        basalt::oldgpu::PatchPictures padded;
        if (!padded.open(file, "inkling2v", 0, true, threads, other)) {
            std::fprintf(stderr, "open: %s; %s\n", err.c_str(), other.c_str());
            return 1;
        }
        for (int at = 0; at < static_cast<int>(sizes.size()); ++at) {
            // TOKENSc: against the CPU however large (minutes above 2,048 cells)
            const int size = sizes[static_cast<size_t>(at)];
            // PICTURE.png: that picture at its own size, against the CPU
            const std::string arg = at + 2 < argc ? argv[at + 2] : "";
            const bool named = arg.find('.') != std::string::npos;
            const bool with_cpu = named || std::abs(size) <= 2048 || (!arg.empty() && arg.back() == 'c');
            const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(std::abs(size)))));
            basalt::vision::Image img;
            if (named) {
                std::ifstream in(arg, std::ios::binary);
                const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                if (!basalt::vision::decode_image(bytes.data(), bytes.size(), img, err)) {
                    std::fprintf(stderr, "%s: %s\n", arg.c_str(), err.c_str());
                    return 1;
                }
            } else {
                img = basalt::vision::to_canvas(drawn(700), {side * 40, side * 40});
            }
            const int cells = named ? ((img.w + 39) / 40) * ((img.h + 39) / 40) : side * side;
            std::vector<float> card, cpu;
            void* region = nullptr;
            const auto room = [&](uint64_t bytes) -> uint8_t* {
                if (region == nullptr && cudaMalloc(&region, bytes) != cudaSuccess) region = nullptr;
                return static_cast<uint8_t*>(region);
            };
            err.clear();
            bool ok = padded.encode_padded(img, cells, room, card, err) && padded.borrowed() > 0;
            if (ok) ok = padded.encode_padded(img, cells, room, card, err);   // again: the first one loaded the kernels
            padded.done();
            cudaFree(region);
            if (!with_cpu) {   // the CPU would take minutes: the card's rows are checked to be numbers, the smaller sizes against the CPU
                bool finite = ok && card.size() == static_cast<size_t>(cells) * (card.size() / static_cast<size_t>(cells)) && !card.empty();
                double sum = 0.0;
                for (size_t i = 0; finite && i < card.size(); ++i) finite = std::isfinite(card[i]), sum += std::fabs(card[i]);
                std::printf("picture of %d cells, class-token tower: %zu values on the card alone, mean size %.4g -> %s%s\n", cells, card.size(),
                            card.empty() ? 0.0 : sum / static_cast<double>(card.size()), finite ? "ok" : "FAILED   <-- WRONG", err.empty() ? "" : (" (" + err + ")").c_str());
                failures |= !finite;
                continue;
            }
            ok = ok && padded.encode_padded(img, cells, {}, cpu, err) && card.size() == cpu.size() && !card.empty();
            double worst = 0.0, diff2 = 0.0, norm2 = 0.0;
            bool finite = true;
            for (size_t i = 0; ok && i < card.size(); ++i) {
                finite = finite && std::isfinite(card[i]);
                worst = std::max(worst, static_cast<double>(std::fabs(card[i] - cpu[i])));
                diff2 += static_cast<double>(card[i] - cpu[i]) * (card[i] - cpu[i]);
                norm2 += static_cast<double>(cpu[i]) * cpu[i];
            }
            const double rel = norm2 > 0.0 ? std::sqrt(diff2 / norm2) : 1.0;
            ok = ok && finite && rel < 2e-2;
            std::printf("picture of %d cells, class-token tower: %zu values, largest difference %.4g, relative %.3g -> %s%s\n", cells, card.size(), worst, rel,
                        ok ? "ok" : "FAILED   <-- WRONG", err.empty() ? "" : (" (" + err + ")").c_str());
            failures |= !ok;
        }
        return failures;
    }
    // Qwen's tower: TOKENS is a square grid, WxH (cells, as 16x32) one that is not square; a video group of two frames at the end
    struct Grid {
        int nx, ny, size;
    };
    std::vector<Grid> grids;
    for (int i = 2; i < argc; ++i) {
        const char* by = std::strchr(argv[i], 'x');
        const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(std::abs(std::atoi(argv[i]))))));
        if (by != nullptr && std::atoi(argv[i]) > 0 && std::atoi(by + 1) > 0) grids.push_back({std::atoi(argv[i]), std::atoi(by + 1), 1});
        else grids.push_back({side, side, std::atoi(argv[i])});
    }
    if (grids.empty()) grids = {{16, 16, 256}, {32, 32, 1024}};
    grids.push_back({16, 16, -256});
    for (const Grid& grid : grids) {
        const int size = grid.size;
        const basalt::vision::Geometry geo;
        const basalt::vision::Size canvas{grid.nx * geo.patch * geo.merge, grid.ny * geo.patch * geo.merge};
        std::vector<float> planar, patches, card, cpu;
        if (size > 0) {
            basalt::vision::normalize_planar(basalt::vision::to_canvas(drawn(700), canvas), planar);
            basalt::vision::patchify(planar, canvas, geo, patches);
        } else {
            std::vector<uint8_t> frames = basalt::vision::to_canvas(drawn(700), canvas).rgb;
            const std::vector<uint8_t> second = basalt::vision::to_canvas(drawn(500), canvas).rgb;
            frames.insert(frames.end(), second.begin(), second.end());
            basalt::vision::patchify_video(frames, 2, canvas, geo, patches);
        }
        void* region = nullptr;
        const auto room = [&](uint64_t bytes) -> uint8_t* {
            if (region == nullptr && cudaMalloc(&region, bytes) != cudaSuccess) region = nullptr;
            return static_cast<uint8_t*>(region);
        };
        bool ok = pictures.encode(patches, canvas, room, card, err) && pictures.borrowed() > 0;
        if (ok) ok = pictures.encode(patches, canvas, room, card, err);   // again: the first one loaded the kernels
        pictures.done();
        cudaFree(region);
        ok = ok && pictures.encode(patches, canvas, {}, cpu, err) && card.size() == cpu.size() && !card.empty();
        double worst = 0.0, diff2 = 0.0, norm2 = 0.0;
        bool finite = true;
        for (size_t i = 0; ok && i < card.size(); ++i) {
            finite = finite && std::isfinite(card[i]);
            worst = std::max(worst, static_cast<double>(std::fabs(card[i] - cpu[i])));
            diff2 += static_cast<double>(card[i] - cpu[i]) * (card[i] - cpu[i]);
            norm2 += static_cast<double>(cpu[i]) * cpu[i];
        }
        const double rel = norm2 > 0.0 ? std::sqrt(diff2 / norm2) : 1.0;
        ok = ok && finite && rel < 2e-2;
        std::printf("%s %d x %d = %d tokens: %zu values, largest difference %.4g, relative %.3g -> %s%s\n", size > 0 ? "picture" : "video group", grid.nx, grid.ny,
                    grid.nx * grid.ny, card.size(), worst, rel,
                    ok ? "ok" : "FAILED   <-- WRONG", err.empty() ? "" : (" (" + err + ")").c_str());
        failures |= !ok;
    }
    return failures;
}
