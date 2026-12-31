// tests/oldgpu/experts_test.cpp - the tier of routed experts gives every pair the bytes of its own expert and row, wherever
// the expert is: on a card, on its way there, in RAM or in the file, for layers of several sizes (needs a GPU).
#include "../core/swapped_form.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/growing_kv.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace basalt::oldgpu;

constexpr int kExperts = 48, kUsed = 4, kWidth = 256, kPart = 64, kRows = 600, kOwn = 100;
constexpr uint64_t kLent = 9u << 20;   // a result: four parts of 64 values
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

/// Up to six layers of experts, of three sizes. A pair's "product": its expert's first and last bytes, its row's first, and what follows
/// the expert.
class Named final : public ExpertModel {
public:
    /// `form`: RAM holds the experts in a form of its own, and `on_card`: the exact product wants them so.
    static inline int beside_pairs_seen = 0;   ///< pairs whose experts the CPU's share took
    explicit Named(size_t layers, bool form = false, bool on_card = false) : on_card_(on_card) {
        shape_.n_in = kWidth, shape_.n_ff = 64, shape_.n_expert = kExperts, shape_.n_used = kUsed;
        constexpr std::pair<size_t, size_t> kSizes[] = {{1u << 20, 72}, {655396, 0}, {1200004, 256}};
        for (size_t l = 0; l < layers; ++l) {
            const auto [bytes, tail] = kSizes[l % 3];
            shape_.layers.push_back({0, 0, section_, bytes, 0, bytes / 2, tail});
            forms_.push_back(form ? std::make_unique<SwappedHalves>(bytes) : nullptr);
            section_ += kExperts * bytes;
        }
    }
    uint64_t section() const { return section_; }
    bool rounds() const override { return true; }
    const basalt::core::ExpertForm* ram_form(int layer) const override { return forms_[static_cast<size_t>(layer)].get(); }
    uint64_t bytes(int most, int, bool) const override { return static_cast<uint64_t>(most) * kWidth * 4; }
    std::unique_ptr<ExpertProduct> make(int most, int total, bool rounded, uint8_t* at, std::string&) const override { return std::make_unique<Product>(shape_, at, at == nullptr ? 0 : bytes(most, total, rounded)); }
    bool ram_form_on_card() const override { return on_card_; }
    bool on_cpu(const Host& h, std::string&) const override {
        const ExpertLayer& l = shape_.layers[static_cast<size_t>(h.layer)];
        for (int p = 0; p < h.rows * kUsed; ++p) {
            if (h.ids[p] < 0) continue;
            const uint8_t* e = h.blobs[h.ids[p]];
            float* out = h.out + static_cast<size_t>(p) * kWidth;
            const size_t turn = h.ram_form && ram_form(h.layer) != nullptr ? l.bytes / 2 : 0;
            std::memcpy(out, e + turn, kPart * 4), std::memcpy(out + kPart, e + (turn > 0 ? turn : l.bytes) - kPart * 4, kPart * 4);
            std::memcpy(out + 2 * kPart, h.x + static_cast<size_t>(p / kUsed) * kWidth, kPart * 4);
            std::fill_n(out + 3 * kPart, kPart, 0.0f);
        }
        return true;
    }

private:
    class Product final : public ExpertProduct {
    public:
        Product(const ExpertShape& s, uint8_t* at, size_t bytes) : s_(s), at_(at), bytes_(bytes) {}
        void begin() override {}
        bool exact(cudaStream_t s, const Launch& l, std::string& err) override { return copy(s, l, 0, err); }
        bool rounded(cudaStream_t s, const Launch& l, std::string& err) override { return copy(s, l, 0x3f, err); }
        // experts in host memory: the rounded product's results, when the layer's launches are queued
        int beside_pairs(int) const override { return 24; }
        bool beside_begin(cudaStream_t, const Launch& l, std::string&) override { return beside_ = l, beside_work_ = *l.work, true; }
        bool beside_end(cudaStream_t s, double& cpu_us, double& steps_us, std::string& err) override {
            beside_.work = &beside_work_;
            for (const Work& w : beside_work_) beside_pairs_seen += static_cast<int>(w.pairs->size());
            cpu_us += 100.0 * static_cast<double>(beside_work_.size()), steps_us += 300.0;
            return copy(s, beside_, 0x3f, err, cudaMemcpyHostToDevice);
        }

    private:
        Launch beside_;
        std::vector<Work> beside_work_;
        /// The last byte of a result says which of the two products ran. `blobs`: where the experts lie.
        bool copy(cudaStream_t s, const Launch& l, int mark, std::string& err, cudaMemcpyKind blobs = cudaMemcpyDeviceToDevice) const {
            const ExpertLayer& e = s_.layers[static_cast<size_t>(l.layer)];
            cudaError_t bad = cudaSuccess;
            const auto put_as = [&](void* to, const void* from, size_t n, cudaMemcpyKind kind) {
                if (bad == cudaSuccess && n > 0) bad = cudaMemcpyAsync(to, from, n, kind, s);
            };
            const auto put = [&](void* to, const void* from, size_t n) { put_as(to, from, n, blobs); };
            if (at_ != nullptr) bad = cudaMemsetAsync(at_, 0xff, bytes_, s);   // memory it was lent
            size_t i = 0;
            for (const Work& w : *l.work)
                for (const int32_t p : *w.pairs) {
                    float* out = l.out + (l.packed ? i++ : static_cast<size_t>(p)) * kWidth;
                    const size_t turn = l.ram_form ? e.bytes / 2 : 0;
                    put(out, w.blob + turn, kPart * 4), put(out + kPart, w.blob + (turn > 0 ? turn : e.bytes) - kPart * 4, kPart * 4);
                    put_as(out + 2 * kPart, l.x + static_cast<size_t>(p / kUsed) * kWidth, kPart * 4, cudaMemcpyDeviceToDevice);
                    if (bad == cudaSuccess) bad = cudaMemsetAsync(out + 3 * kPart, 0, kPart * 4, s);
                    if (blobs == cudaMemcpyDeviceToDevice) put(out + 3 * kPart, w.blob + e.bytes, std::min<size_t>(e.tail, kPart * 4 - 4));   // host memory has no tail
                    if (bad == cudaSuccess && mark != 0) bad = cudaMemsetAsync(reinterpret_cast<uint8_t*>(out + kWidth) - 1, mark, 1, s);
                }
            if (bad != cudaSuccess) err = cudaGetErrorString(bad);
            return bad == cudaSuccess;
        }
        const ExpertShape& s_;
        uint8_t* at_;
        size_t bytes_;
    };
    bool on_card_ = false;
    uint64_t section_ = 0;
    std::vector<std::unique_ptr<basalt::core::ExpertForm>> forms_;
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
    Visit() = default;
    Visit(const Visit&) = delete;
    ~Visit() {
        for (void* p : {static_cast<void*>(ids), static_cast<void*>(x_h), static_cast<void*>(out_h), static_cast<void*>(off)}) cudaFreeHost(p);
        cudaFree(x), cudaFree(out);
    }
    int layer = 0, rows = 0;
    bool prompt = false, rounded = false;
    int32_t* ids = host<int32_t>(kRows * kUsed);
    float *x_h = host<float>(kRows * kWidth), *out_h = host<float>(kRows * kUsed * kWidth);
    uint8_t* off = host<uint8_t>(kRows * kUsed);
    float *x = device<float>(kRows * kWidth), *out = device<float>(kRows * kUsed * kWidth);
};

/// Holds the link up in one direction, on a stream of its own.
class Traffic {
public:
    Traffic() { cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking); }
    Traffic(const Traffic&) = delete;
    ~Traffic() {
        cudaStreamSynchronize(stream_), cudaStreamDestroy(stream_);
        cudaFreeHost(host_), cudaFree(card_);
    }
    void to_card() { cudaMemcpyAsync(card_, host_, kBytes, cudaMemcpyHostToDevice, stream_); }
    void to_host() { cudaMemcpyAsync(host_, card_, kBytes, cudaMemcpyDeviceToHost, stream_); }
    bool on() const { return cudaStreamQuery(stream_) == cudaErrorNotReady; }
    void wait() { cudaStreamSynchronize(stream_); }

private:
    static constexpr size_t kBytes = size_t{512} << 20;
    uint8_t *host_ = host<uint8_t>(kBytes), *card_ = device<uint8_t>(kBytes);
    cudaStream_t stream_ = nullptr;
};

/// A tier over a model's experts, room for `resident` of the first layer's on each card, and the stage around it.
class Bench {
public:
    /// `lent`: bytes the stage borrows for chunks over kOwn rows; 0: no chunk borrows. `kv_positions`: of a K/V that grows, 0: none;
    /// `two`: and of a second conversation's beside it. `tight`: a start that may be refused; `opened` says how it went.
    /// `link`: bytes a second to the card, 0: timed.
    Bench(int main_card, int helper, const Named& model, const std::vector<uint8_t>& section, const std::string& path, double resident, uint64_t most_ram, uint64_t lent = 0, uint64_t later_bytes = 0, int64_t kv_positions = 0, bool two = false, uint64_t pictures = 0, bool tight = false, double prompt_use = 1.0, double link = 0.0, int long_ring = 0, std::vector<int> passes = {})
        : model_(model), section_(section), lent_(lent) {
        cudaSetDevice(main_card);
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        const int layers = static_cast<int>(model.shape().layers.size());
        RoutedExperts::Setup s;
        s.model = &model, s.blobs = section.data(), s.file = basalt::core::FileRange(path, 0, model.section()), s.most_ram = most_ram;
        s.link[0] = link;
        s.max_rows = kRows, s.own_rows = lent > 0 ? kOwn : 0, s.lent_bytes = lent, s.full_chunks = lent == 0 || long_ring > 0, s.long_ring = long_ring, s.device = main_card, s.helper = helper, s.stream = stream, s.later_bytes = later_bytes, s.picture_bytes = pictures, s.prompt_use = prompt_use, s.passes = std::move(passes);
        for (int e = 0; e < kExperts; ++e)
            for (int l = 0; l < layers; ++l) s.ranked.emplace_back(l, e);
        if (kv_positions > 0) {
            bool refused = false;
            kv_pool.pool.set_budget(UINT64_MAX);
            for (uint8_t*& c : cells) c = static_cast<uint8_t*>(kv.add(kCell, kv_positions, err));
            if (!kv_pool.open_reservoir(err) || !kv.back(kKvStep, kv_pool, stream, refused, err)) std::exit(1);
            s.kv = &kv, s.kv_pool = &kv_pool, s.kv_positions = kv_positions;
            if (two) {
                for (uint8_t*& c : others) c = static_cast<uint8_t*>(other.add(kCell, kv_positions, err));
                if (!other.back(kKvStep, kv_pool, stream, refused, err)) std::exit(1);
                s.more_kv.push_back(&other);
            }
        }
        bool ok = tier.open(s, err);
        const size_t want = static_cast<size_t>(resident * static_cast<double>(model.shape().layers[0].bytes)) + basalt::core::ExpertCache::kReadPast;
        size_t least = room();
        if (helper >= 0) {   // as much free memory on both
            cudaSetDevice(helper);
            const size_t there = room();
            cudaSetDevice(there > least ? helper : main_card);
            if (there != least) cudaMalloc(&ballast_, std::max(there, least) - std::min(there, least));
            least = std::min(least, there);
            cudaSetDevice(main_card);
        }
        opened = ok = ok && least > want && tier.fill(least - want, err) && tier.hold(err);
        if (tight) return;
        check(ok && (tier.slots() > 0 || resident < 3.0) && (lent > 0 || tier.slots() < tier.total()), "opened with " + std::to_string(tier.slots()) + " of " + std::to_string(tier.total()) + " experts on the cards" + (lent > 0 ? ", " + std::to_string(tier.lendable()) + " places to lend " : " ") + err);
    }
    ~Bench() {
        tier.close();
        cudaStreamDestroy(stream);
        cudaFree(ballast_);
    }

    int ring = -1;   ///< the upload ring's parts a long chunk asks for beside the side's own (-1: all)
    /// A forward visits every layer twice, as a looped model does; `pick`: slot j's expert.
    template <class Pick>
    bool forward(int rows, bool prompt, bool rounded, const Pick& pick) {
        need_ = lent_ > 0 && rows > kOwn ? lent_ / kRows * static_cast<uint64_t>(rows) : 0;   // as a stage whose buffers grow with the rows
        bool good = tier.ready(rows, need_, err, ring);
        if (need_ > 0) good = good && cudaMemsetAsync(tier.lent(), 0xff, need_, stream) == cudaSuccess;
        good = good && tier.begin(prompt, rounded, err);
        for (int l = 0; good && l < std::min(layers, static_cast<int>(model_.shape().layers.size())); ++l) {
            int64_t hits[2] = {};
            for (int pass = 0; good && pass < 2; ++pass) {
                Visit& v = visits_[pass];
                v.layer = l, v.rows = rows, v.prompt = prompt, v.rounded = rounded;
                for (int r = 0; r < rows; ++r)
                    for (int j = 0; j < kUsed; ++j) v.ids[r * kUsed + j] = pass ? visits_[0].ids[r * kUsed + j] : pick(j);
                for (int i = 0; i < rows * kWidth; ++i) v.x_h[i] = static_cast<float>(rng() % 1000);
                cudaMemcpyAsync(v.x, v.x_h, static_cast<size_t>(rows) * kWidth * 4, cudaMemcpyHostToDevice, stream);
                if (pass > 0) late = traffic != nullptr && traffic->on(), good = tier.settle(err);
                RoutedExperts::Call c;
                c.layer = l, c.rows = rows, c.prompt = prompt, c.rounded = rounded, c.ids = v.ids, c.x = v.x, c.host_x = v.x_h, c.out = v.out, c.host_out = v.out_h, c.off = v.off;
                hits[pass] = -tier.hits();
                good = good && (!prompt || tier.read_ahead(l, rows, err)) && tier.run(c, err) && cudaStreamSynchronize(stream) == cudaSuccess;
                hits[pass] += tier.hits();
            }
            again += hits[1] - hits[0];
            first_hits = l == 0 ? hits[0] : first_hits + hits[0];
            good = good && right(visits_[0]) && right(visits_[1]);
        }
        tier.end(rows);
        return good && (need_ == 0 || untouched());
    }

    /// Waits for the experts that begin() sent into places beside the last row.
    bool landed() { return tier.sides()[0]->card.uploads().collect(true, err); }

    static constexpr uint64_t kCell = 2048;
    basalt::core::SharedKvPool kv_pool;
    basalt::core::PooledKv kv, other;
    uint8_t *cells[2] = {}, *others[2] = {};
    cudaStream_t stream = nullptr;
    RoutedExperts tier;
    std::string err;
    std::mt19937 rng{5};
    int64_t again = 0;   ///< pairs that hit on the second visit and missed on the first
    int64_t first_hits = 0;   ///< pairs of the last forward that hit on the first visit of their layer: their experts had places before it
    int layers = 1 << 30;     ///< a forward visits the first ones only
    const Traffic* traffic = nullptr;
    bool opened = false;
    bool late = false;   ///< `traffic` was still on at the last second visit

private:
    /// What the stage wrote into the memory it was lent.
    bool untouched() {
        std::vector<uint8_t> v(need_);
        return cudaMemcpy(v.data(), tier.lent(), need_, cudaMemcpyDeviceToHost) == cudaSuccess && std::all_of(v.begin(), v.end(), [](uint8_t b) { return b == 0xff; });
    }
    bool right(const Visit& v) {
        if (cudaMemcpy(got_.data(), v.out, static_cast<size_t>(v.rows) * kUsed * kWidth * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        const ExpertLayer& l = model_.shape().layers[static_cast<size_t>(v.layer)];
        for (int p = 0; p < v.rows * kUsed; ++p) {
            const uint8_t* e = section_.data() + l.file_at + static_cast<size_t>(v.ids[p]) * l.bytes;
            float row[kWidth] = {};
            std::memcpy(row, e, kPart * 4), std::memcpy(row + kPart, e + l.bytes - kPart * 4, kPart * 4);
            std::memcpy(row + 2 * kPart, v.x_h + static_cast<size_t>(p / kUsed) * kWidth, kPart * 4);
            if (v.rounded) reinterpret_cast<uint8_t*>(row + kWidth)[-1] = 0x3f;
            const float* got = (v.off[p] ? v.out_h : got_.data()) + static_cast<size_t>(p) * kWidth;
            if (std::memcmp(row, got, sizeof row) == 0) continue;
            return err += "(" + wrong(v, p, l, e, row, got) + ")", false;
        }
        return true;
    }
    /// Which product is wrong, where it was computed, and in which of its parts.
    std::string wrong(const Visit& v, int p, const ExpertLayer& l, const uint8_t* e, const float* want, const float* got) const {
        std::string s = "layer " + std::to_string(v.layer) + ", expert " + std::to_string(v.ids[p]) + ", row " + std::to_string(p / kUsed) + " of " + std::to_string(v.rows) + (v.prompt ? " of a prompt" : "") +
                        (&v == &visits_[1] ? ", second visit" : ", first visit") + (v.off[p] ? ", in host memory" : ", on the card") + ": values";
        constexpr const char* kParts[] = {" of its first bytes", " of its last bytes", " of its row", " behind it"};
        for (int k = 0; k < 4; ++k) {
            const int n = static_cast<int>(std::inner_product(want + k * kPart, want + (k + 1) * kPart, got + k * kPart, 0, std::plus<>(), [](float a, float b) { return std::memcmp(&a, &b, 4) != 0 ? 1 : 0; }));
            if (n > 0) s += " " + std::to_string(n) + " of " + std::to_string(kPart) + kParts[k];
        }
        const uint8_t* half = e + l.bytes / 2;
        return s + (std::memcmp(got, half, kPart * 4) == 0 && std::memcmp(got + kPart, half - kPart * 4, kPart * 4) == 0 ? ": it was read in the other form" : "");
    }

    const Named& model_;
    const std::vector<uint8_t>& section_;
    const uint64_t lent_;
    uint64_t need_ = 0;   ///< bytes the chunk at hand borrows
    void* ballast_ = nullptr;
    Visit visits_[2];
    std::vector<float> got_ = std::vector<float>(kRows * kUsed * kWidth);
};

/// Experts from a window that moves on, so that they change places all the time.
void moving(int helper, const Named& model, const std::vector<uint8_t>& section, const std::string& path, uint64_t most_ram, uint64_t lent = 0, double resident = 27.0) {
    Bench b(0, helper, model, section, path, resident, most_ram, lent);
    int step = 0;
    const uint64_t in_file = b.tier.in_file_bytes();
    const auto forward = [&](int rows, bool prompt, bool rounded = false) { return b.forward(rows, prompt, rounded, [&](int j) { return (step * 9 + j * 5 + static_cast<int>(b.rng() % 5)) % kExperts; }); };
    bool longer = true, shorter = true, single = true;
    for (int i = 0; i < 6; ++i, ++step) longer &= forward(kRows, true, true);
    check(longer, "long chunks " + b.err);
    for (int i = 0; i < 12; ++i, ++step) shorter &= forward(48, true);
    check(shorter, "short prompts " + b.err);
    bool ends = true;
    for (int i = 0; i < 12; ++i, ++step) ends &= forward(i % 3 == 0 ? 1 : 5 * i, true, true);
    check(ends, "the few last rows of a long prompt get its products, none the CPU's " + b.err);
    check(model.ram_form(0) != nullptr || Named::beside_pairs_seen > 0, "experts of a long prompt computed in host memory beside the link: " + std::to_string(Named::beside_pairs_seen) + " pairs");
    check(b.again > 0, "second visits read places that first ones gave away: " + std::to_string(b.again) + " pairs");
    for (int i = 0; i < 120; ++i) single &= forward(1, false), step += i % 10 == 0;
    check(single, "decoded rows " + b.err);
    for (int i = 0; i < 3; ++i, ++step) longer &= forward(i % 2 ? 48 : kRows, true, i % 2 == 0);
    check(longer, "chunks after them " + b.err);
    check(b.tier.in_file_bytes() <= in_file, "no expert was left to the file: " + std::to_string(b.tier.in_file_bytes() >> 20) + " MiB there, " + std::to_string(in_file >> 20) + " at the start");
}

/// An expert from the file is still on its way into its place when a hotter one takes that place.
void late_upload(const std::vector<uint8_t>& section, const std::string& path) {
    const Named model(1);
    const size_t blob = model.shape().layers[0].bytes;
    Bench b(0, -1, model, section, path, 8.5, 24 * blob);   // experts 0 .. 7 on the card, 20 more in RAM and room for 4
    const auto row = [&](std::initializer_list<int> ids) { return b.forward(1, false, false, [&](int j) { return ids.begin()[j]; }); };
    bool ok = true;
    for (int i = 0; i < 6; ++i) ok &= row({1, 2, 3, 4}) && row({5, 6, 7, 1});   // 0 is the coldest
    Traffic traffic, more;   // an upload takes whichever of a card's two copy engines is free (GTX 10)
    constexpr int kFile = kExperts - 1, kRam = 8;
    ok &= row({kFile, 1, 2, 3});
    traffic.to_card(), more.to_card();
    ok &= row({kRam, kRam, kRam, 1});   // the file's expert sets out for the place of 0
    const bool late = !b.tier.sides()[0]->card.holds(0);
    ok &= row({kFile, kFile, 1, 2});    // and loses it to the other
    traffic.wait(), more.wait();
    for (int i = 0; i < 6; ++i) ok &= row({kFile, kRam, 0, 1});
    check(late && ok, std::string("a place taken again before its expert arrived") + (late ? " " : ": the upload was not late ") + b.err);
}

/// A chunk of fewer rows borrows fewer places, and the next one, longer or shorter, finds its experts.
void lending_by_rows(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    Bench b(0, -1, model, section, path, 130.0, UINT64_MAX, kLent);
    const auto all = [](int j) { return j; };
    const auto& side = *b.tier.sides()[0];
    const auto lent = [&] { return side.lent_to - side.lent_now; };
    bool ok = b.forward(kRows, true, true, all);
    const int32_t whole = lent();
    ok &= whole == side.lent_to - side.lent_from;
    ok &= b.forward(kRows / 3, true, true, all);
    const int32_t third = lent();
    ok &= b.forward(kRows / 2, true, true, all);
    const int32_t half = lent();
    ok &= b.forward(kRows, true, true, all) && lent() == whole && b.forward(kRows / 3, true, true, all) && lent() == third;
    ok &= b.forward(1, false, false, all) && b.forward(kRows / 2, true, true, all) && lent() == half && b.forward(1, false, false, all);
    check(ok && third > 0 && third < half && half < whole,
          "a shorter chunk borrows fewer places: " + std::to_string(third) + ", " + std::to_string(half) + " and " + std::to_string(whole) + " " + b.err);
    // with fewer parts of the ring a loan begins later, and the owner's rows lie up against the parts it has
    b.ring = 1;
    ok = b.forward(kRows, true, true, all);
    const int32_t one = lent();
    b.ring = 0;
    ok &= b.forward(kRows / 3, true, true, all);
    const int32_t none = lent();
    b.ring = -1;
    ok &= b.forward(1, false, false, all) && b.forward(kRows, true, true, all) && lent() == whole;
    check(ok && none < third && one < whole, "a shorter ring borrows fewer places: " + std::to_string(none) + " for " + std::to_string(third) + ", " + std::to_string(one) + " for " + std::to_string(whole) + " " + b.err);
}

/// A longer upload ring for long chunks takes more places of experts, and the results stay the same.
void longer_ring(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    const auto all = [](int j) { return j; };
    int32_t lent[2] = {};
    std::string parts, errors;
    bool ok = true;
    for (const int more : {0, 2}) {
        const int want = RoutedExperts::kRing + more;
        Bench b(0, -1, model, section, path, 200.0, UINT64_MAX, kLent, 0, 0, false, 0, false, 1.0, 0.0, want);
        const auto& side = *b.tier.sides()[0];
        int step = 0;
        const auto moved = [&](int j) { return (step * 9 + j * 5) % kExperts; };
        for (; step < 6; ++step) ok &= b.forward(kRows, true, true, moved) && b.forward(1, false, false, moved);
        ok &= b.forward(kRows, true, true, all) && side.ring() == want;
        lent[more > 0] = side.lent_to - side.lent_now;
        parts += (parts.empty() ? "" : " and ") + std::to_string(side.ring()), errors += b.err;
    }
    check(ok && lent[1] > lent[0], "upload rings of " + parts + " parts take " + std::to_string(lent[0]) + " and " + std::to_string(lent[1]) + " places " + errors);
}

/// A picture's encoder borrows the last places, then a chunk of the same prompt borrows its own, shorter and longer ones.
void pictures_then_chunks(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    constexpr uint64_t kPictures = 14u << 20;   // more than the longest chunk: its places begin no later
    Bench b(0, -1, model, section, path, 130.0, UINT64_MAX, kLent, 0, 0, false, kPictures);
    const auto all = [](int j) { return j; };
    const auto& side = *b.tier.sides()[0];
    const auto lent = [&] { return side.lent_to - side.lent_now; };
    const auto encode = [&] {
        uint8_t* at = b.tier.lend_pictures(kPictures, b.err);
        std::vector<uint8_t> v(kPictures);
        return at != nullptr && cudaMemset(at, 0xee, kPictures) == cudaSuccess && cudaMemcpy(v.data(), at, kPictures, cudaMemcpyDeviceToHost) == cudaSuccess &&
               std::all_of(v.begin(), v.end(), [](uint8_t x) { return x == 0xee; });
    };
    bool ok = b.forward(1, false, false, all) && encode();
    const int32_t picture = lent();
    ok &= b.forward(kRows / 3, true, true, all);
    const int32_t third = lent();
    ok &= b.forward(1, false, false, all) && encode() && lent() == picture && b.forward(kRows, true, true, all);
    const int32_t whole = lent();
    // from a chunk's loan straight to the encoder's, and back to a chunk
    ok &= encode() && lent() == picture && b.forward(kRows / 3, true, true, all) && lent() == third && b.forward(1, false, false, all) && lent() == 0;
    check(ok && third > 0 && third < whole && whole <= picture,
          "a picture's places go back before a chunk takes its own: " + std::to_string(picture) + ", then " + std::to_string(third) + " and " + std::to_string(whole) + " " + b.err);
}

/// A chunk borrows places while experts from the file are still on their way there.
void late_lending(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    Bench b(0, -1, model, section, path, 130.0, 150u << 20, kLent);
    const auto all = [](int j) { return j; };
    bool ok = b.forward(kRows, true, true, all);
    constexpr int kFile = kExperts - 1;   // the ranking's last ones are not in RAM
    const auto row = [&] { return b.forward(1, false, false, [](int j) { return kFile - j; }); };
    ok &= row();
    Traffic traffic;
    traffic.to_card();
    ok &= row();
    bool late = false;
    const auto& side = *b.tier.sides()[0];
    for (int32_t p = side.lent_from; p < b.tier.slots(); ++p) late |= !side.card.holds(p);
    ok &= b.forward(kRows, true, true, all);
    traffic.wait();
    ok &= row() && row() && b.forward(48, true, true, all) && row();
    check(late && ok, std::string("places are lent while experts are on their way there") + (late ? " " : ": they were not late ") + b.err);
}

/// A card with room for every expert keeps them all: long chunks have memory of their own.
void apart(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    Bench b(0, -1, model, section, path, 450.0, UINT64_MAX, kLent);
    const auto any = [&](int) { return static_cast<int>(b.rng() % kExperts); };
    const bool ok = b.forward(kRows, true, true, any) && b.forward(1, false, false, any) && b.forward(48, true, true, any) && b.forward(kRows, true, true, any);
    check(ok && b.tier.slots() == b.tier.total() && b.tier.lendable() == 0 && b.tier.hits() == b.tier.lookups(), "nothing is lent where everything fits " + b.err);
}

/// Decoded rows that are not counted (a timing at the start): the tier's counts stand, and the experts they used off the card are
/// where they were; the same rows counted bring them onto the card beside the next one, for the row after it, and there they are
/// read as they lie: in the file's form or RAM's.
void uncounted(const Named& model, const std::vector<uint8_t>& section, const std::string& path, double link = 0.0) {
    Bench b(0, -1, model, section, path, 27.0, UINT64_MAX, 0, 0, 0, false, 0, false, 1.0, link);
    const auto cold = [](int j) { return kExperts - 1 - j; };   // the last of the ranking
    const int64_t hits = b.tier.hits(), lookups = b.tier.lookups(), places = b.tier.slots();
    bool ok = true;
    b.tier.uncounted(true);
    for (int i = 0; i < 40; ++i) ok &= b.forward(1, false, false, cold);
    b.tier.uncounted(false);
    check(ok && b.tier.hits() == hits && b.tier.lookups() == lookups && b.tier.slots() == places, "rows that are not counted get their products and add no lookup and no hit " + b.err);
    ok = b.forward(1, false, false, cold);
    const int64_t looked = b.tier.lookups() - lookups;
    check(ok && looked > 0 && b.first_hits == 0, "the experts they used 40 times were still off the card: " + std::to_string(looked) + " lookups of the next row, " + std::to_string(b.first_hits) + " hits on first visits " + b.err);
    ok = b.forward(1, false, false, cold) && b.landed() && b.forward(1, false, false, cold);
    check(ok && b.first_hits > 0, "one counted row brought them onto it beside the next: " + std::to_string(b.first_hits) + " hits on the first visits of the row after " + b.err);
}

/// A prompt's use counts what the setup says: experts that written rows have used on six visits give way to those that four rows
/// of a prompt use (eight visits), and keep their places where a prompt row counts 0.3 of a written one.
void prompt_use(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    for (const double use : {1.0, 0.3}) {
        Bench b(0, -1, model, section, path, 27.0, UINT64_MAX, 0, 0, 0, false, 0, false, use);
        const auto cold = [](int j) { return kExperts - 1 - j; };
        bool ok = true;
        for (int round = 0; round < 3; ++round)
            for (int first = 0; first + 2 * kUsed <= kExperts; first += kUsed) ok &= b.forward(1, false, false, [first](int j) { return first + j; });
        ok &= b.forward(4, true, false, cold) && b.forward(1, false, false, cold) && b.forward(1, false, false, cold) && b.landed() && b.forward(1, false, false, cold);
        check(ok && (b.first_hits > 0) == (use == 1.0), "a prompt's use counting " + std::to_string(use).substr(0, 3) + (use == 1.0 ? " brings its experts onto the card: " : " leaves the written rows' experts there: ") +
                                                            std::to_string(b.first_hits) + " hits on the third row's first visits " + b.err);
    }
}

/// Experts of layers that a token passes more often take no places of the others', however much they are used: the first and
/// the fourth of six layers have experts of one size.
void passes(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    for (const bool told : {false, true}) {
        Bench b(0, -1, model, section, path, 27.0, UINT64_MAX, 0, 0, 0, false, 0, false, 1.0, 0.0, 0, told ? std::vector<int>{2, 1, 1, 1, 1, 1} : std::vector<int>{});
        const auto start = [](int j) { return j; };
        bool ok = b.forward(1, false, false, start);
        const int64_t all = b.first_hits;
        b.layers = 1;
        for (int round = 0; round < 6; ++round)
            for (int first = kExperts - 2 * kUsed; first < kExperts; first += kUsed) ok &= b.forward(1, false, false, [first](int j) { return first + j; }) && b.landed();
        const bool took = b.forward(1, false, false, [](int j) { return kExperts - 1 - j; }) && b.first_hits > 0;
        b.layers = 1 << 30;
        ok &= b.forward(1, false, false, start);
        check(ok && took && (b.first_hits >= all - kUsed) == told, std::string(told ? "layers passed as often change places among themselves: " : "any layer's experts take any place: ") +
                                                                       std::to_string(b.first_hits) + " of " + std::to_string(all) + " hits " + b.err);
    }
}

/// A card without room for a long chunk's buffers beside its reserve still opens: they lie in places taken of the reserve.
void no_room(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    Bench b(0, -1, model, section, path, 2.5, UINT64_MAX, kLent);
    const auto any = [&](int) { return static_cast<int>(b.rng() % kExperts); };
    const bool ok = b.forward(kRows, true, true, any) && b.forward(1, false, false, any) && b.forward(48, true, true, any) && b.forward(kRows, true, true, any);
    check(ok && b.tier.slots() > 0 && b.tier.lendable() > 0, "a nearly full card has " + std::to_string(b.tier.slots()) + " places, for a long chunk's buffers " + b.err);
}

/// With less and less room the places go one by one, while the K/V and a long chunk's buffers with a long ring want theirs:
/// the ring gets shorter first, and what still lacks comes out of the reserve. Results stay the same.
void less_and_less(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    constexpr int64_t kMost = 12 * kKvStep;
    constexpr int kStep = 24, kWant = RoutedExperts::kRing + 6;
    bool ok = true;
    int64_t before = 0, largest = 0;
    int least = kWant;
    std::string errors, places;
    for (int resident = 248; resident >= 80; resident -= kStep) {
        Bench b(0, -1, model, section, path, resident, UINT64_MAX, kLent, 0, kMost, false, 0, true, 1.0, 0.0, kWant);
        const auto any = [&](int) { return static_cast<int>(b.rng() % kExperts); };
        bool refused = false;
        ok = ok && b.opened && b.forward(kRows, true, true, any) && b.forward(1, false, false, any);
        const int64_t slots = b.tier.slots();
        ok = ok && b.tier.hold_kv(kMost, false, refused, b.err) && !refused && b.forward(kRows, true, true, any) && b.forward(1, false, false, any);   // the whole K/V, and a long chunk beside it
        if (before > 0) largest = std::max(largest, before - slots);
        before = slots, least = std::min(least, b.tier.sides()[0]->ring()), errors += b.err, places += " " + std::to_string(slots);
    }
    check(ok && before > 0 && largest <= kStep * 3 / 2 && least < kWant, "places with less and less room:" + places + "; the ring of " + std::to_string(kWant) + " parts went down to " + std::to_string(least) + " " + errors);
}

/// The K/V takes the last places step by step, keeps what is in it, and gives them back.
void growing(int helper, const Named& model, const std::vector<uint8_t>& section, const std::string& path, uint64_t lent) {
    constexpr int64_t kMost = 12 * kKvStep;
    Bench b(0, helper, model, section, path, lent > 0 ? 230.0 : 130.0, UINT64_MAX, lent, 0, kMost);
    const auto any = [&](int) { return static_cast<int>(b.rng() % kExperts); };
    // the K/V moves after a chunk that has borrowed a part of the places
    const auto use = [&] {
        bool good = true;
        for (int i = 0; i < 10; ++i) good = good && b.forward(1, false, false, any);
        return good && b.forward(kRows, true, true, any) && b.forward(48, true, false, any) && b.forward(kRows / 3, true, true, any);
    };
    const int64_t first = b.tier.slots();
    bool ok = use(), kept = true, refused = false;
    int64_t least = first;
    const uint64_t at_once = b.kv.growth(kMost);
    uint64_t stepped = 0;
    for (int64_t p = kKvStep; ok && p < kMost; p += kKvStep) {
        stepped += b.kv.growth(kv_step(p, kMost));
        ok = b.tier.moves_kv(p, false) && b.tier.hold_kv(p, false, refused, b.err) && !b.tier.moves_kv(p, true) && use();
        for (uint8_t* c : b.cells) cudaMemset(c + (p - 1) * Bench::kCell, static_cast<int>(p / kKvStep), Bench::kCell);
        least = std::min(least, b.tier.slots());
    }
    std::vector<uint8_t> row(Bench::kCell);
    for (int64_t p = kKvStep; p < kMost; p += kKvStep)
        for (uint8_t* c : b.cells) {
            cudaMemcpy(row.data(), c + (p - 1) * Bench::kCell, row.size(), cudaMemcpyDeviceToHost);
            kept &= std::all_of(row.begin(), row.end(), [&](uint8_t v) { return v == static_cast<uint8_t>(p / kKvStep); });
        }
    check(ok && kept && least < first && least == b.tier.steady(), "the K/V grew into " + std::to_string(first - least) + " of " + std::to_string(first) + " places and kept its rows " + b.err);
    check(stepped == at_once, "its steps take " + std::to_string(stepped) + " bytes, all at once " + std::to_string(at_once));
    // a K/V that asks for more than the last places have
    basalt::core::PooledKv more;
    basalt::core::ExpertCache& places = b.tier.sides()[0]->card.cache();
    const int64_t mapped = places.mapped_bytes(), far = 64 * kMost;
    KvMove past;
    bool gone = false;
    std::string why;
    past.want = far, past.lend = [&](int64_t) { gone = true; };
    ok = more.add(Bench::kCell, far, b.err) != nullptr && !move_kv(more, b.kv_pool, places, past, why);
    check(ok && past.refused && !gone && places.mapped_bytes() == mapped && more.backed() == 0 && use(), "more than the last places have is refused and nothing moves " + why + " " + b.err);
    const uint64_t pages = b.kv_pool.reservoir.owned_bytes();
    ok = b.tier.hold_kv(1, true, refused, b.err) && b.tier.slots() == first && b.kv_pool.reservoir.owned_bytes() < pages && use() && use();
    check(ok, "and gave them back " + b.err);
}

/// Two conversations' K/Vs take the last places in turn and keep their rows; together they stop at one whole context's
/// room, and what one gives back the other can take.
void two_kvs(int helper, const Named& model, const std::vector<uint8_t>& section, const std::string& path, uint64_t lent) {
    constexpr int64_t kMost = 12 * kKvStep, kEach = 5 * kKvStep;
    Bench b(0, helper, model, section, path, lent > 0 ? 230.0 : 130.0, UINT64_MAX, lent, 0, kMost, true);
    basalt::core::PooledKv& other = b.other;
    uint8_t* const* others = b.others;
    const auto any = [&](int) { return static_cast<int>(b.rng() % kExperts); };
    const auto use = [&] {
        bool good = b.forward(kRows, true, true, any) && b.forward(48, true, false, any);
        for (int i = 0; i < 10; ++i) good = good && b.forward(1, false, false, any);
        return good;
    };
    const auto mark = [&](uint8_t* const* cells, int64_t p, int add) {
        for (int i = 0; i < 2; ++i) cudaMemset(cells[i] + (p - 1) * Bench::kCell, add + static_cast<int>(p / kKvStep), Bench::kCell);
    };
    const auto marked = [&](uint8_t* const* cells, int64_t to, int add) {
        std::vector<uint8_t> row(Bench::kCell);
        bool kept = true;
        for (int64_t p = kKvStep; p <= to; p += kKvStep)
            for (int i = 0; i < 2; ++i) {
                cudaMemcpy(row.data(), cells[i] + (p - 1) * Bench::kCell, row.size(), cudaMemcpyDeviceToHost);
                kept &= std::all_of(row.begin(), row.end(), [&](uint8_t v) { return v == static_cast<uint8_t>(add + p / kKvStep); });
            }
        return kept;
    };
    const int64_t first = b.tier.slots();
    bool ok = use() && others[0] != nullptr && others[1] != nullptr, refused = false;
    for (int64_t p = kKvStep; ok && p <= kEach; p += kKvStep) {
        ok = b.tier.hold_kv(p, false, refused, b.err) && b.tier.hold_kv(p, false, refused, b.err, &other) && use();
        mark(b.cells, p, 0), mark(others, p, 100);
    }
    const int64_t both = b.tier.slots();
    check(ok && both < first && both > b.tier.steady() && marked(b.cells, kEach, 0) && marked(others, kEach, 100),
          "two K/Vs grew in turn into " + std::to_string(first - both) + " of " + std::to_string(first) + " places and kept their rows " + b.err);
    std::string why;
    const int64_t backed = other.backed();
    const bool held = b.tier.hold_kv(kMost, false, refused, why, &other);
    check(!held && refused, "more than one whole context's room is refused " + why);
    ok = b.tier.slots() == both && other.backed() == backed && use() && marked(b.cells, kEach, 0) && marked(others, kEach, 100);
    check(ok, "and nothing moved: " + std::to_string(b.tier.slots()) + " places, " + std::to_string(other.backed()) + " positions " + b.err);
    ok = b.tier.hold_kv(1, true, refused, b.err) && b.tier.slots() > both && marked(others, kEach, 100) && use() &&
         b.tier.hold_kv(kEach + 3 * kKvStep, false, refused, b.err, &other) && marked(others, kEach, 100) && use();
    check(ok, "what one gave back the other took, with its rows kept " + b.err);
    // alone, a K/V reaches the whole context as often as it likes: pages a trim left in the pool do not count against it
    ok = b.tier.hold_kv(1, true, refused, b.err, &other);
    for (int again = 0; ok && again < 2; ++again)
        ok = b.tier.hold_kv(kMost, false, refused, b.err) && b.tier.slots() == b.tier.steady() && use() && b.tier.hold_kv(1, true, refused, b.err) && use();
    check(ok && b.tier.slots() == first, "one of them alone grows to the whole context twice " + b.err);
    // a step is too little to give back while its conversation may go on; one that left the card gives it at once
    ok = b.tier.hold_kv(kKvStep, false, refused, b.err, &other) && b.tier.moves_kv(1, true, &other, true) && !b.tier.moves_kv(1, true, &other) &&
         !b.tier.hold_kv(kMost, false, refused, why) && refused;
    check(ok, "a step that the other keeps is missing for the whole context " + b.err);
    ok = b.tier.hold_kv(1, true, refused, b.err, &other, true) && !b.tier.moves_kv(1, true, &other, true) && b.tier.hold_kv(kMost, false, refused, b.err) &&
         b.tier.slots() == b.tier.steady() && use() && marked(others, 1, 100);
    check(ok, "a conversation that left the card gave its step back, and the other one grew to the whole context " + b.err);
}

/// A card whose free memory beside the reserve is less than the K/V of the whole context: one conversation starts, with places
/// that the K/V takes later and that lie in the reserve in part; two are refused.
void tight_start(const Named& model, const std::vector<uint8_t>& section, const std::string& path) {
    constexpr int64_t kMost = 12 * kKvStep;
    {
        Bench b(0, -1, model, section, path, 40.0, UINT64_MAX, 0, 0, kMost, false, 0, true);
        const auto any = [&](int) { return static_cast<int>(b.rng() % kExperts); };
        bool refused = false;
        const auto use = [&] { return b.forward(kRows, true, true, any) && b.forward(1, false, false, any); };
        const int64_t places = b.tier.slots();
        const bool ok = b.opened && places > 0 && b.kv.backed() < kMost && use() && b.tier.hold_kv(kMost, false, refused, b.err) && !refused && b.kv.backed() == kMost && use();
        check(ok, "one conversation starts with " + std::to_string(places) + " places on a card that lacks room for its whole K/V beside the reserve, and it grows to that " + b.err);
    }
    Bench b(0, -1, model, section, path, 40.0, UINT64_MAX, 0, 0, kMost, true, 0, true);
    check(!b.opened && b.err.find("2 conversations") != std::string::npos, "two are refused: " + b.err);
}

/// Experts of a chunk stay in places whose own experts are still on their way to RAM when the layer runs again.
void late_place(const std::vector<uint8_t>& section, const std::string& path) {
    const Named model(1);
    Bench b(0, -1, model, section, path, 8.5, 24 * model.shape().layers[0].bytes);
    Traffic traffic;
    b.traffic = &traffic;
    traffic.to_host();
    bool ok = b.forward(48, true, false, [](int j) { return 8 + j; });
    const bool late = b.late && b.again > 0;
    ok &= b.forward(48, true, false, [](int j) { return j; });   // back from RAM
    check(late && ok, std::string("a layer runs again while its places are written") + (late ? " " : ": they were not late ") + b.err);
}

/// What the owner takes after fill() costs the main card places and the helper none.
void later(int helper, const std::vector<uint8_t>& section, const std::string& path) {
    const Named model(1);   // places of one size
    constexpr int kFewer = 5;
    const auto slots = [&](uint64_t bytes) { return Bench(0, helper, model, section, path, 12.0, UINT64_MAX, 0, bytes).tier.slots(); };
    const int64_t all = slots(0), left = slots(kFewer * model.shape().layers[0].bytes);
    check(std::abs(all - left - kFewer) <= 1, "room for " + std::to_string(kFewer) + " experts kept on the main card: " + std::to_string(all) + " places, then " + std::to_string(left));
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    const Named model(3), large(6);
    std::vector<uint8_t> section(large.section());
    std::mt19937_64 rng(3);
    for (size_t i = 0; i + 8 <= section.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(&section[i], &v, 8);
    }
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("oldgpu_experts_test." + std::to_string(std::random_device{}()));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(section.data()), static_cast<std::streamsize>(section.size()));
    std::printf("one card\n");
    moving(-1, model, section, path.string(), UINT64_MAX);
    std::printf("most experts in the file\n");
    moving(-1, model, section, path.string(), 30u << 20);
    late_upload(section, path.string()), late_place(section, path.string());
    later(-1, section, path.string());
    if (cards > 1) std::printf("with a helper\n"), moving(1, model, section, path.string(), UINT64_MAX), later(1, section, path.string());
    std::printf("long chunks borrow places\n");
    moving(-1, large, section, path.string(), UINT64_MAX, kLent, 130.0);
    moving(-1, large, section, path.string(), 150u << 20, kLent, 130.0);
    if (cards > 1) moving(1, large, section, path.string(), UINT64_MAX, kLent, 115.0);
    lending_by_rows(large, section, path.string()), longer_ring(large, section, path.string());
    pictures_then_chunks(large, section, path.string());
    late_lending(large, section, path.string());
    apart(large, section, path.string()), no_room(large, section, path.string());
    uncounted(model, section, path.string());
    std::printf("the same in RAM's form, for cards that read the file's, and for cards that read RAM's\n");
    uncounted(Named(3, true), section, path.string()), uncounted(Named(3, true, true), section, path.string());
    passes(large, section, path.string());
    prompt_use(model, section, path.string());
    std::printf("the same in RAM's form, for cards that read the file's, and for cards that read RAM's\n");
    uncounted(Named(3, true), section, path.string()), uncounted(Named(3, true, true), section, path.string());
    std::printf("and behind a slow link, where begin() sends the experts and no layer does\n");
    for (const auto& [form, on_card] : {std::pair{false, false}, {true, false}, {true, true}}) uncounted(Named(3, form, on_card), section, path.string(), 1e9);
    std::printf("a K/V that grows\n");
    growing(-1, large, section, path.string(), 0), growing(-1, large, section, path.string(), kLent);
    if (cards > 1) growing(1, large, section, path.string(), kLent);
    two_kvs(-1, large, section, path.string(), 0), two_kvs(-1, large, section, path.string(), kLent);
    if (cards > 1) two_kvs(1, large, section, path.string(), kLent);
    tight_start(large, section, path.string()), less_and_less(large, section, path.string());
    std::printf("a form in RAM\n");
    const Named formed(3, true);
    moving(cards > 1 ? 1 : -1, formed, section, path.string(), UINT64_MAX);
    moving(-1, formed, section, path.string(), 30u << 20);
    std::printf("and on the cards while they decode\n");
    const Named turned(3, true, true);
    moving(cards > 1 ? 1 : -1, turned, section, path.string(), UINT64_MAX);
    moving(-1, turned, section, path.string(), 30u << 20);
    const Named both(6, true, true);
    moving(cards > 1 ? 1 : -1, both, section, path.string(), UINT64_MAX, kLent, cards > 1 ? 115.0 : 130.0);
    std::filesystem::remove(path);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
