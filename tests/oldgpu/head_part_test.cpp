// tests/oldgpu/head_part_test.cpp - the output matrix on two cards: the first rows' logits on one and HeadPart's on every
// visible card, for one row and for a window's, against the whole matrix on one card (the same bits), and their joined lists
// against the whole row's highest values.
#include "oldgpu/head_part.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::oldgpu;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
bool good(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    constexpr int kVocab = 20000, kEmbd = 256, kWindow = 3, kListed = 40;
    const size_t V = kVocab, E = kEmbd, first = static_cast<size_t>(HeadPart::first(kVocab));
    std::mt19937 rng(11);
    std::normal_distribution<float> value;
    std::vector<uint8_t> w(matrix_bytes(kQ8, kVocab, kEmbd));
    for (size_t i = 0; i < w.size(); i += 34) {
        const uint16_t scale = static_cast<uint16_t>(0x1400 + rng() % 0x0800);
        std::memcpy(&w[i], &scale, 2);
        for (size_t j = 0; j < 32; ++j) w[i + 2 + j] = static_cast<uint8_t>(rng());
    }
    expect(first > 0 && first < V && first % 256 == 0 && w.size() == V * (E / 32) * 34, "each card has rows of the matrix");

    // the stage's card: the whole matrix, for what is wanted, and its first rows
    cudaSetDevice(0);
    uint8_t* dw = nullptr;
    float *dx = nullptr, *whole = nullptr, *mine = nullptr, *x = nullptr, *logits = nullptr;
    RowList list;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    const size_t listed = static_cast<size_t>(top_room(kMostTop)) * sizeof(TopLogit);
    if (!good(cudaMalloc(&dw, w.size())) || !good(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)) || !good(cudaMalloc(&dx, kWindow * E * 4)) ||
        !good(cudaMalloc(&whole, kWindow * V * 4)) || !good(cudaMalloc(&mine, kWindow * first * 4)) || !good(cudaMalloc(&list.scratch, kTopScratch * 4)) ||
        !good(cudaMalloc(&list.card, listed)) || !good(cudaHostAlloc(&list.host, listed, cudaHostAllocPortable)) ||
        !good(cudaHostAlloc(&x, kWindow * E * 4, cudaHostAllocPortable)) || !good(cudaHostAlloc(&logits, V * 4, cudaHostAllocPortable)) ||
        !good(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) || !good(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming)))
        return 1;
    Matrix all, head;
    all.type = head.type = kQ8, all.w = head.w = dw, all.n_in = head.n_in = kEmbd;
    all.n_out = kVocab, head.n_out = static_cast<int>(first);
    Dense dense;
    std::string err;
    for (int g = 0; g < cards; ++g) {
        HeadPart::Head h;
        h.type = kQ8, h.host = w.data(), h.bytes = w.size(), h.n_vocab = kVocab, h.n_embd = kEmbd, h.rows = kWindow;
        HeadPart rest;
        const std::string card = "the last rows on card " + std::to_string(g);
        bool ok = rest.open(h, g, err);
        expect(ok && rest.rows() == kVocab - static_cast<int>(first) && HeadPart::bytes(h) >= matrix_bytes(kQ8, rest.rows(), kEmbd), card + ": opened " + err);
        for (const int rows : {1, kWindow}) {
            for (size_t i = 0; i < static_cast<size_t>(rows) * E; ++i) x[i] = value(rng);
            cudaSetDevice(0);
            ok = ok && good(cudaMemcpyAsync(dx, x, static_cast<size_t>(rows) * E * 4, cudaMemcpyHostToDevice, stream)) && dense.run(stream, all, dx, whole, rows, false, err) &&
                 good(cudaStreamSynchronize(stream));
            std::vector<float> want(static_cast<size_t>(rows) * V);
            ok = ok && good(cudaMemcpy(want.data(), whole, want.size() * 4, cudaMemcpyDeviceToHost));
            // as a stage does: its rows are ready, the other card starts, both queue a row's logits or lists
            ok = ok && good(cudaEventRecord(ready, stream)) && rest.start(x, rows, ready, err) && dense.run(stream, head, dx, mine, rows, false, err);
            for (int r = 0; ok && r < rows; ++r) {
                const std::string what = card + ", row " + std::to_string(r) + " of " + std::to_string(rows);
                std::fill(logits, logits + V, -1.0f);
                ok = rest.give(r, logits, err) && good(cudaMemcpyAsync(logits, mine + static_cast<size_t>(r) * first, first * 4, cudaMemcpyDeviceToHost, stream)) &&
                     good(cudaStreamSynchronize(stream)) && rest.wait(err);
                const float* row = want.data() + static_cast<size_t>(r) * V;
                expect(ok && std::memcmp(logits, row, V * 4) == 0, what + ": the logits of the whole matrix, bit for bit " + err);
                basalt::model::ShortList both;
                ok = ok && rest.list(r, kListed, 0.7f, err) && good(list.queue(mine + static_cast<size_t>(r) * first, static_cast<int>(first), kListed, 0.7f, stream)) &&
                     good(cudaStreamSynchronize(stream)) && rest.wait(err);
                const bool whole_lists = ok && add_listed(list.host, kListed, 0, both) && rest.add_listed(kListed, both);
                std::vector<float> sorted(row, row + V);
                std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });
                bool same = whole_lists && both.ids.size() >= static_cast<size_t>(kListed) && both.sums.size() == 2;
                size_t above = 0;
                for (size_t i = 0; same && i < both.ids.size(); ++i) {
                    same = both.ids[i] >= 0 && both.ids[i] < kVocab && both.logits[i] == row[both.ids[i]] && (i == 0 || both.ids[i] > both.ids[i - 1]);
                    above += both.logits[i] >= sorted[kListed - 1];
                }
                expect(same && above == static_cast<size_t>(std::count_if(sorted.begin(), sorted.end(), [&](float v) { return v >= sorted[kListed - 1]; })),
                       what + ": the joined lists hold the row's " + std::to_string(kListed) + " highest values " + err);
            }
        }
        cudaSetDevice(0);
    }
    std::printf("head_part_test: %s\n", failures == 0 ? "ok" : (std::to_string(failures) + " FAILED").c_str());
    return failures != 0;
}
