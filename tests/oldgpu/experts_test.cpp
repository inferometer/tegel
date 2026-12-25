// tests/oldgpu/experts_test.cpp - the tier of routed experts gives every pair the bytes of its own expert and row, wherever
// the expert is: on a card, on its way there, in RAM or in the file, for layers of several sizes (needs a GPU).
#include "oldgpu/experts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
using namespace basalt::oldgpu;

constexpr int kExperts = 48, kUsed = 4, kWidth = 256, kPart = 64, kRows = 600;   // a result: four parts of 64 values
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

/// A pair's "product": its expert's first and last bytes, its row's first, and what follows the expert.
class Named final : public ExpertModel {
public:
    Named() {
        shape_.n_in = kWidth, shape_.n_ff = 64, shape_.n_expert = kExperts, shape_.n_used = kUsed;
        for (const auto& [bytes, tail] : {std::pair<size_t, size_t>{1u << 20, 72}, {655396, 0}, {1200004, 256}}) {
            shape_.layers.push_back({0, 0, section_, bytes, 0, bytes / 2, tail});
            section_ += kExperts * bytes;
        }
    }
    uint64_t section() const { return section_; }
    bool rounds() const override { return true; }
    uint64_t bytes(int, int, bool) const override { return 0; }
    std::unique_ptr<ExpertProduct> make(int, int, bool, std::string&) const override { return std::make_unique<Product>(shape_); }
    bool on_cpu(const Host& h, std::string&) const override {
        const ExpertLayer& l = shape_.layers[static_cast<size_t>(h.layer)];
        for (int p = 0; p < h.rows * kUsed; ++p) {
            if (h.place[p] < 0) continue;
            const uint8_t* e = h.base + static_cast<size_t>(h.place[p]) * h.stride;
            float* out = h.out + static_cast<size_t>(p) * kWidth;
            std::memcpy(out, e, kPart * 4), std::memcpy(out + kPart, e + l.bytes - kPart * 4, kPart * 4);
            std::memcpy(out + 2 * kPart, h.x + static_cast<size_t>(p / kUsed) * kWidth, kPart * 4);
            std::fill_n(out + 3 * kPart, kPart, 0.0f);
        }
        return true;
    }

private:
    class Product final : public ExpertProduct {
    public:
        explicit Product(const ExpertShape& s) : s_(s) {}
        void begin() override {}
        bool exact(cudaStream_t s, const Launch& l, std::string& err) override { return copy(s, l, 0, err); }
        bool rounded(cudaStream_t s, const Launch& l, std::string& err) override { return copy(s, l, 0x3f, err); }

    private:
        /// The last byte of a result says which of the two products ran.
        bool copy(cudaStream_t s, const Launch& l, int mark, std::string& err) const {
            const ExpertLayer& e = s_.layers[static_cast<size_t>(l.layer)];
            cudaError_t bad = cudaSuccess;
            const auto put = [&](void* to, const void* from, size_t n) {
                if (bad == cudaSuccess && n > 0) bad = cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, s);
            };
            size_t i = 0;
            for (const Work& w : *l.work)
                for (const int32_t p : *w.pairs) {
                    float* out = l.out + (l.packed ? i++ : static_cast<size_t>(p)) * kWidth;
                    put(out, w.blob, kPart * 4), put(out + kPart, w.blob + e.bytes - kPart * 4, kPart * 4);
                    put(out + 2 * kPart, l.x + static_cast<size_t>(p / kUsed) * kWidth, kPart * 4);
                    if (bad == cudaSuccess) bad = cudaMemsetAsync(out + 3 * kPart, 0, kPart * 4, s);
                    put(out + 3 * kPart, w.blob + e.bytes, std::min<size_t>(e.tail, kPart * 4 - 4));
                    if (bad == cudaSuccess && mark != 0) bad = cudaMemsetAsync(reinterpret_cast<uint8_t*>(out + kWidth) - 1, mark, 1, s);
                }
            if (bad != cudaSuccess) err = cudaGetErrorString(bad);
            return bad == cudaSuccess;
        }
        const ExpertShape& s_;
    };
    uint64_t section_ = 0;
};

template <class T>
T* host(size_t n) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) std::exit(1);
    return static_cast<T*>(p);
}
template <class T>
T* device(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) std::exit(1);
    return static_cast<T*>(p);
}
size_t room() {
    size_t left = 0, all = 0;
    cudaMemGetInfo(&left, &all);
    return left;
}

/// One run()'s rows and results.
struct Visit {
    int layer = 0, rows = 0;
    bool prompt = false;
    int32_t* ids = host<int32_t>(kRows * kUsed);
    float *x_h = host<float>(kRows * kWidth), *out_h = host<float>(kRows * kUsed * kWidth);
    uint8_t* off = host<uint8_t>(kRows * kUsed);
    float *x = device<float>(kRows * kWidth), *out = device<float>(kRows * kUsed * kWidth);
};

void tier(int main_card, int helper, const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    cudaSetDevice(main_card);
    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    std::mt19937 rng(5);
    std::string err;
    Visit visits[2];
    RoutedExperts::Setup s;
    s.model = &model, s.blobs = section.data(), s.file.path = path, s.file.offset = 0, s.file.bytes = section.size();
    s.max_rows = kRows, s.full_chunks = true, s.device = main_card, s.helper = helper, s.stream = stream;
    for (int e = 0; e < kExperts; ++e)
        for (int l = 0; l < 3; ++l) s.ranked.emplace_back(l, e);
    RoutedExperts tier;
    bool ok = tier.open(s, err);
    // room for about a fifth of the experts on each card
    const size_t want = static_cast<size_t>(model.section()) / 5;
    size_t least = room();
    void* ballast = nullptr;
    if (helper >= 0) {
        cudaSetDevice(helper);
        const size_t there = room();
        cudaSetDevice(there > least ? helper : main_card);
        if (const size_t more = there > least ? there - least : least - there; more > 0) cudaMalloc(&ballast, more);
        least = std::min(least, there);
        cudaSetDevice(main_card);
    }
    ok = ok && least > want && tier.fill(least - want, err) && tier.hold(err);
    check(ok && tier.slots() > 0 && tier.slots() < tier.total(), "opened with " + std::to_string(tier.slots()) + " of " + std::to_string(tier.total()) + " experts on the cards " + err);

    std::vector<float> got(kRows * kUsed * kWidth);
    const auto right = [&](const Visit& v) {
        if (cudaMemcpy(got.data(), v.out, static_cast<size_t>(v.rows) * kUsed * kWidth * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        const ExpertLayer& l = model.shape().layers[static_cast<size_t>(v.layer)];
        const bool rounded = v.prompt && v.rows > 64;
        for (int p = 0; p < v.rows * kUsed; ++p) {
            const uint8_t* e = section.data() + l.file_at + static_cast<size_t>(v.ids[p]) * l.bytes;
            float row[kWidth] = {};
            std::memcpy(row, e, kPart * 4), std::memcpy(row + kPart, e + l.bytes - kPart * 4, kPart * 4);
            std::memcpy(row + 2 * kPart, v.x_h + static_cast<size_t>(p / kUsed) * kWidth, kPart * 4);
            if (rounded) reinterpret_cast<uint8_t*>(row + kWidth)[-1] = 0x3f;
            if (std::memcmp(row, (v.off[p] ? v.out_h : got.data()) + static_cast<size_t>(p) * kWidth, sizeof row) != 0) return false;
        }
        return true;
    };
    // a forward visits every layer twice, as a looped model does, and its experts come from a window that moves on
    int64_t again = 0;
    int step = 0;
    const auto forward = [&](int rows, bool prompt) {
        bool good = tier.begin(prompt, err);
        for (int l = 0; good && l < 3; ++l) {
            int64_t hits[2] = {};
            for (int pass = 0; good && pass < 2; ++pass) {
                Visit& v = visits[pass];
                v.layer = l, v.rows = rows, v.prompt = prompt;
                for (int r = 0; r < rows; ++r)
                    for (int j = 0; j < kUsed; ++j) v.ids[r * kUsed + j] = pass ? visits[0].ids[r * kUsed + j] : (step * 9 + j * 5 + static_cast<int>(rng() % 5)) % kExperts;
                for (int i = 0; i < rows * kWidth; ++i) v.x_h[i] = static_cast<float>(rng() % 1000);
                cudaMemcpyAsync(v.x, v.x_h, static_cast<size_t>(rows) * kWidth * 4, cudaMemcpyHostToDevice, stream);
                if (pass > 0) good = tier.settle(err);
                RoutedExperts::Call c;
                c.layer = l, c.rows = rows, c.prompt = prompt, c.ids = v.ids, c.x = v.x, c.host_x = v.x_h, c.out = v.out, c.host_out = v.out_h, c.off = v.off;
                hits[pass] = -tier.hits();
                good = good && (!prompt || tier.read_ahead(l, rows, err)) && tier.run(c, err) && cudaStreamSynchronize(stream) == cudaSuccess;
                hits[pass] += tier.hits();
            }
            again += hits[1] - hits[0];
            good = good && right(visits[0]) && right(visits[1]);
        }
        tier.end(rows);
        ++step;
        return good;
    };
    bool longer = true, shorter = true, single = true;
    for (int i = 0; i < 6; ++i) longer &= forward(kRows, true);
    check(longer, "long chunks " + err);
    for (int i = 0; i < 12; ++i) shorter &= forward(48, true);
    check(shorter, "short chunks " + err);
    check(again > 0, "second visits read places that first ones gave away: " + std::to_string(again) + " pairs");
    for (int i = 0; i < 120; ++i) single &= forward(1, false), step -= i % 10 != 0;
    check(single, "decoded rows " + err);
    for (int i = 0; i < 3; ++i) longer &= forward(i % 2 ? 48 : kRows, true);
    check(longer, "chunks after them " + err);
    cudaFree(ballast);
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    const Named model;
    std::vector<uint8_t> section(model.section());
    std::mt19937_64 rng(3);
    for (size_t i = 0; i + 8 <= section.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(&section[i], &v, 8);
    }
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("oldgpu_experts_test." + std::to_string(std::random_device{}()));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(section.data()), static_cast<std::streamsize>(section.size()));
    std::printf("one card\n");
    tier(0, -1, model, section, path.string());
    if (cards > 1) std::printf("with a helper\n"), tier(0, 1, model, section, path.string());
    std::filesystem::remove(path);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
