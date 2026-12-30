// tests/oldgpu/expert_room_test.cpp - experts' places over contexts, K/V formats, cuts and cards for every model that uses
// RoutedExperts: they fall steadily, and no card loses them all over a few MiB.
#include "oldgpu/expert_room.hpp"

#include <cstdio>
#include <string>

using namespace basalt::oldgpu;

namespace {

int failures = 0, deals = 0, lost = 0;   // `lost`: without a place
void check(bool ok, const std::string& what) {
    if (!ok && ++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}

constexpr double kMiB = 1 << 20;
constexpr int64_t mib(double n) { return static_cast<int64_t>(n * kMiB); }

/// What the start logs of December 2026 say of a pack: all its experts and its K/V a layer on average, the largest place. The
/// rest is rounded: what a layer has beside its experts, and what a chunk of 4,096 rows borrows beside the ring.
struct Shape {
    const char* name;
    int layers;
    double dense, experts, place, buffers;   // MiB, `buffers` of a card, the others of a layer
    double kv16, kv8;                        // bytes a position that grow into places; 0: none do, or the runtime has no such form
    int ring;                                // the longest a card asks for
};
constexpr Shape kShapes[] = {
    {"Hy4.1-flash IQ2_XXS", 42, 146, 942, 2.1, 820, 347, 206, 32},
    {"NemoChonk", 44, 105, 1040, 3.2, 1130, 212, 122, 8},
    {"Inkling 2 Mini IQ4_NL", 24, 55, 547, 4.3, 700, 374, 228, 16},
    {"Nemotron Cascade 3 Q8_0 experts", 52, 40, 294, 5.4, 470, 0, 0, 8},
    {"Gemma 4 26B IQ2_XXS", 30, 60, 349, 2.8, 500, 301, 0, 8},
    {"Qwen3.6-35B-A3B IQ2_M", 40, 50, 230, 1.0, 450, 508, 270, 8},
};
constexpr int64_t kContexts[] = {32768, 65536, 98304, 131072, 163840, 196608, 229376, 262144};
constexpr double kCards[] = {6, 8, 11, 12, 24};

/// What the parts of a deal may take together: nothing is promised twice, and nothing beyond the reserve is silent.
void sound(const RoomAsk& a, const Room& r, const std::string& what) {
    ++deals, lost += r.places < a.place;
    const int64_t kv = r.growth > 0 ? 0 : a.every, buffers = r.apart ? r.lent : 0;
    check(r.places + kv + buffers <= std::max<int64_t>(a.left, 0) + r.reserve, what + ": the parts take more than there is and than it says");
    check(r.growth == 0 || r.places >= r.growth + r.lent, what + ": the places do not hold the K/V's growth and the buffers");
    check(r.growth > 0 || r.apart || r.places >= r.lent, what + ": the places do not hold the buffers");
    check(r.ring >= std::min(a.least_ring, a.ring) && r.ring <= a.ring, what + ": the ring");
    check(r.lent == a.lent - (a.ring - r.ring) * a.part, what + ": the buffers without the ring's parts");
}

/// Not even the reserve holds the K/V and the buffers with the shortest ring: the start is refused, or has its last few MiB without an expert.
bool full(const RoomAsk& a) {
    return a.left + a.reserve < held_in_places(a.growth, a.lent - (a.ring - a.least_ring) * a.part, a.place);
}

RoomAsk asked(const Shape& s, double card, int64_t context, double kv, int first, int last) {
    const int n = last - first;
    RoomAsk a;
    a.place = mib(s.place), a.part = 16 * a.place, a.ring = s.ring, a.least_ring = 4, a.reserve = mib(512);
    a.left = mib(card * 1024 - 700 - 512 - s.dense * n - 420);   // the desktop and the driver, the reserve, the layers, a stage's own buffers
    a.experts = mib(s.experts * n);
    a.growth = a.every = static_cast<int64_t>(kv * static_cast<double>(context - 4096) * n);
    a.lent = mib(s.buffers) + (s.ring - 3) * a.part;
    return a;
}

void contexts() {
    for (const Shape& s : kShapes)
        for (const double card : kCards)
            for (const double kv : {s.kv16, s.kv8})
                for (int cut = kv > 0 || s.kv16 == 0 ? s.layers / 3 : s.layers + 1; cut <= s.layers; ++cut) {
                    int64_t before = -1, growth = 0;
                    for (const int64_t context : kContexts) {
                        const RoomAsk a = asked(s, card, context, kv, 0, cut);
                        if (a.left <= 0) break;   // the card does not hold these layers
                        const Room r = deal_room(a);
                        if (full(a)) break;
                        const std::string what = std::string(s.name) + ", " + std::to_string(static_cast<int>(card)) + " GB, " + std::to_string(cut) + " layers, " + std::to_string(static_cast<int>(kv)) +
                                                 " bytes of K/V, context " + std::to_string(context) + ": " + std::to_string(r.places >> 20) + " MiB of places";
                        sound(a, r, what);
                        // where nothing more than the reserve is short, experts have places
                        if (a.growth + a.lent <= a.left) check(r.places >= std::min(a.experts, a.growth + r.lent), what + ", though the K/V and the buffers fit");
                        if (before >= 0) check(before - r.places <= a.growth - growth + 2 * a.place + kPlacesSpare, what + ", " + std::to_string(before >> 20) + " before");
                        before = r.places, growth = a.growth;
                    }
                }
}

/// A few MiB less memory cost a few MiB of places.
void cards() {
    for (const Shape& s : kShapes)
        for (const int64_t context : kContexts) {
            RoomAsk a = asked(s, 24, context, s.kv16, 0, s.layers * 2 / 3);
            int64_t before = -1;
            for (a.left = int64_t{16} << 30; a.left > 0; a.left -= mib(1)) {
                const Room r = deal_room(a);
                if (full(a)) break;
                const std::string what = std::string(s.name) + ", context " + std::to_string(context) + ", " + std::to_string(a.left >> 20) + " MiB free: " + std::to_string(r.places >> 20) + " MiB of places";
                sound(a, r, what);
                if (before >= 0) check(before - r.places <= mib(1) + 2 * a.place + kPlacesSpare, what + ", " + std::to_string(before >> 20) + " with 1 MiB more");
                before = r.places;
            }
        }
}

/// The start of 31 December that wrote at 61 ms a token: Hy4.1-flash, 25 layers on an RTX 3070, 128K context, a ring of 32 parts.
void the_start() {
    RoomAsk a;
    a.place = mib(2.1), a.part = 16 * a.place, a.ring = 32, a.least_ring = 4, a.reserve = mib(512);
    a.experts = mib(24 * 951), a.growth = a.every = mib(1054), a.lent = mib(720) + 29 * a.part;
    a.left = held_in_places(a.growth, a.lent, a.place) - mib(5);
    const Room r = deal_room(a);
    check(r.places == a.left && r.ring == 31 && r.missing == mib(5) && r.reserve == 0, "5 MiB short: " + std::to_string(r.places >> 20) + " MiB of places, a ring of " + std::to_string(r.ring) + " parts");
}

}  // namespace

int main() {
    the_start(), contexts(), cards();
    std::printf("%s: %d deals, %d of them without a place for an expert\n", failures ? "FAILED" : "all passed", deals, lost);
    return failures != 0;
}
