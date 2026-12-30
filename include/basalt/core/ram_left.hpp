// include/basalt/core/ram_left.hpp - what a start says about the RAM it leaves to the rest of the system.  A model whose
// experts fill the RAM leaves --ram-reserve-mib and little more: fine for a server, thin for a desktop with a browser
// open.  Text only: nothing here changes what the engine takes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::core {

/// The readings of one start, in bytes: the RAM available before the load and after it, the machine's RAM, and
/// --ram-reserve-mib.
struct RamLeft {
    uint64_t before = 0, left = 0, total = 0, reserve = 0;
};

/// Under this much available RAM after the load the start warns: 4 GiB, or a tenth of the machine's RAM if that is more.
inline uint64_t ram_left_floor(uint64_t total) { return std::max<uint64_t>(uint64_t{4} << 30, total / 10); }

/// The line every start prints.
inline std::string ram_left_line(const RamLeft& r) {
    char t[256];
    const uint64_t taken = r.before > r.left ? r.before - r.left : 0;
    std::snprintf(t, sizeof t, "RAM: %.1f GiB were available, the load took %.1f, %.1f GiB stay for everything else (--ram-reserve-mib %llu)",
                  static_cast<double>(r.before) / 0x1p30, static_cast<double>(taken) / 0x1p30, static_cast<double>(r.left) / 0x1p30,
                  static_cast<unsigned long long>(r.reserve >> 20));
    return t;
}

/// The warning when less than ram_left_floor() stays, with the flag that keeps the floor and its price; empty otherwise.
/// The reserve it names is the present one plus what is missing, which is also what experts held in RAM would give up.
inline std::string ram_left_warning(const RamLeft& r) {
    const uint64_t floor = ram_left_floor(r.total);
    if (r.left >= floor) return {};
    const uint64_t missing = floor - r.left;
    char t[420];
    std::snprintf(t, sizeof t,
                  "only %.1f GiB of RAM stay for everything else, under %.1f GiB: other programs may be swapped out. --ram-reserve-mib %llu keeps "
                  "that much; a model that holds experts in RAM then reads about %.1f GiB of them from the SSD when a token needs them, which is slower",
                  static_cast<double>(r.left) / 0x1p30, static_cast<double>(floor) / 0x1p30,
                  static_cast<unsigned long long>((r.reserve + missing + ((uint64_t{1} << 20) - 1)) >> 20), static_cast<double>(missing) / 0x1p30);
    return t;
}

}  // namespace basalt::core
