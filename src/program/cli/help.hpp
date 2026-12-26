#pragma once

/// The program's name in what it prints for a person: the help, and the lines of `serve` before the server starts, `doctor` and
/// `config`. The engine's log lines keep the tag `basalt <area>:` (basalt/log.hpp).
#define BASALT_PROGRAM "tegel"

namespace basalt::program::cli {

void usage();

}  // namespace basalt::program::cli
