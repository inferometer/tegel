// tests/core/ram_left_test.cpp - the start's line about the RAM it leaves, and when it warns (include/basalt/core/ram_left.hpp).
#include "basalt/core/ram_left.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failures;
}
constexpr uint64_t kGiB = uint64_t{1} << 30;

}  // namespace

int main() {
    using namespace basalt::core;
    check(ram_left_floor(16 * kGiB) == 4 * kGiB, "a machine with 16 GiB: 4 GiB");
    check(ram_left_floor(40 * kGiB) == 4 * kGiB, "a tenth of 40 GiB is the 4 GiB");
    check(ram_left_floor(64 * kGiB) == 64 * kGiB / 10, "a machine with 64 GiB: a tenth");

    RamLeft r;
    r.before = 42 * kGiB, r.left = 5 * kGiB, r.total = 60 * kGiB, r.reserve = 2 * kGiB;
    const std::string line = ram_left_line(r);
    check(line == "RAM: 42.0 GiB were available, the load took 37.0, 5.0 GiB stay for everything else (--ram-reserve-mib 2048)", "the line of a full start");
    const std::string w = ram_left_warning(r);
    check(w.find("only 5.0 GiB") != std::string::npos && w.find("under 6.0 GiB") != std::string::npos, "it warns under a tenth of the RAM");
    check(w.find("--ram-reserve-mib 3072 ") != std::string::npos, "the reserve it names is the present one and the missing GiB");
    check(w.find("about 1.0 GiB") != std::string::npos, "the price is what is missing");

    r.left = 6 * kGiB;
    check(ram_left_warning(r).empty(), "no warning at the floor");
    r.left = 12 * kGiB;
    check(ram_left_warning(r).empty(), "no warning with room");
    r.before = 3 * kGiB, r.left = 4 * kGiB;   // another program gave memory back meanwhile
    check(ram_left_line(r).find("the load took 0.0") != std::string::npos, "nothing taken is not a negative figure");
    r.total = 8 * kGiB, r.left = 3 * kGiB + kGiB / 2, r.reserve = 0;
    check(ram_left_warning(r).find("--ram-reserve-mib 512 ") != std::string::npos, "with the guard off it names the missing part");

    if (failures == 0) std::printf("ram_left_test: ok\n");
    return failures == 0 ? 0 : 1;
}
