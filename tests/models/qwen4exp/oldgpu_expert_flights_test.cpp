// tests/models/qwen4exp/oldgpu_expert_flights_test.cpp - experts sent to a card while it decodes: a reader ordered behind a
// flight sees all of its bytes and the zeros after them, also once every place has been used again.
#include "models/qwen4exp/oldgpu_expert_flights.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using basalt::models::qwen4exp::oldgpu::ExpertFlights;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no CUDA device\n"), 77;
    constexpr size_t kBytes = 1500004, kZeros = 252, kPlace = kBytes + kZeros;
    constexpr int kLayers = 40, kEach = 5, kExperts = 8;   // 200 sends, so every place serves four times
    uint8_t *ram = nullptr, *back = nullptr, *card = nullptr;
    cudaStream_t up = nullptr, reader = nullptr;
    check(cudaMallocHost(&ram, kExperts * kBytes) == cudaSuccess && cudaMallocHost(&back, kEach * kPlace) == cudaSuccess &&
              cudaMalloc(&card, ExpertFlights::kMost * kPlace) == cudaSuccess && cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking) == cudaSuccess &&
              cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking) == cudaSuccess,
          "memory and streams");
    if (failed) return 1;
    for (int e = 0; e < kExperts; ++e)
        for (size_t i = 0; i < kBytes; ++i) ram[e * kBytes + i] = static_cast<uint8_t>((i * 31 + i / 251 + static_cast<size_t>(e) * 97) | 1);
    check(cudaMemsetAsync(card, 0xEE, ExpertFlights::kMost * kPlace, up) == cudaSuccess, "fill");

    ExpertFlights f;
    check(f.open(up, std::vector<double>(kLayers + 1, 100.0)) == cudaSuccess, "open");
    check(f.busy_us() == 0.0 && f.find(0, 0) == nullptr, "nothing under way at first");
    for (int l = 0; l < kLayers; ++l) {
        for (int k = 0; k < kEach; ++k) {
            const int e = (l + k) % kExperts;
            check(f.send(l, e, card + static_cast<size_t>(f.next()) * kPlace, ram + e * kBytes, kBytes, kZeros) == cudaSuccess, "send");
        }
        check(f.busy_us() > 0.0, "the link has work after a send");
        check(f.sent_for(l) == kEach && f.sent_for(l + 1) == 0, "a layer's flights are counted");
        // what the next layer gets early stays known when this one is done
        if (l + 1 < kLayers) check(f.find(l + 1, 0) == nullptr, "nothing is known that was not sent");
        for (int k = 0; k < kEach; ++k) {
            const ExpertFlights::Flight* at = f.find(l, (l + k) % kExperts);
            check(at != nullptr, "a sent expert is found");
            if (at == nullptr) return 1;
            check(f.before(reader, *at) == cudaSuccess, "order");
            check(cudaMemcpyAsync(back + static_cast<size_t>(k) * kPlace, at->blob, kPlace, cudaMemcpyDeviceToHost, reader) == cudaSuccess, "read back");
        }
        check(cudaStreamSynchronize(reader) == cudaSuccess, "readers");
        for (int k = 0; k < kEach; ++k) {
            const uint8_t* b = back + static_cast<size_t>(k) * kPlace;
            check(f.landed(*f.find(l, (l + k) % kExperts)) && f.rest_us(*f.find(l, (l + k) % kExperts)) == 0.0, "what a reader has seen has landed");
            check(std::equal(b, b + kBytes, ram + (l + k) % kExperts * kBytes), "an expert's bytes");
            check(std::all_of(b + kBytes, b + kPlace, [](uint8_t v) { return v == 0; }), "zeros behind it");
        }
        f.forget(l);
        check(f.find(l, l % kExperts) == nullptr, "a finished layer's are forgotten");
    }
    check(f.send(kLayers, 0, card, ram, kBytes, 0) == cudaSuccess && f.send(kLayers, 1, card + kPlace, ram, kBytes, 0) == cudaSuccess, "send");
    f.drop(kLayers, 0);
    check(f.send(kLayers, 2, card + 2 * kPlace, ram, kBytes, 0, 1e6) == cudaSuccess && f.busy_us() > 5e5, "what the link does for others comes first");
    check(f.find(kLayers, 0) == nullptr && f.find(kLayers, 1) != nullptr, "only the dropped one is gone");
    check(f.settle() == cudaSuccess, "settle");
    check(cudaStreamQuery(up) == cudaSuccess && f.find(kLayers, 1) == nullptr, "nothing is under way once settled");
    f.close();
    (void) cudaStreamDestroy(up), (void) cudaStreamDestroy(reader);
    (void) cudaFree(card), (void) cudaFreeHost(ram), (void) cudaFreeHost(back);
    std::printf(failed ? "oldgpu_expert_flights_test: %d failures\n" : "oldgpu_expert_flights_test: ok\n", failed);
    return failed != 0;
}
