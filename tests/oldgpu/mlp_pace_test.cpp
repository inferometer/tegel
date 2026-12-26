// tests/oldgpu/mlp_pace_test.cpp - who has a part in a few rows of the MLPs in host memory, by the times the CPU and the link took.
#include "oldgpu/mlp_pace.hpp"

#include <cmath>
#include <cstdio>

using basalt::oldgpu::MlpPace;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

int main() {
    // an MLP of 171 MB on a Ryzen 5 2600 with a GTX 1080 behind eight lanes, as measured: milliseconds for 1, 4, 8 and 16 rows
    constexpr double kBytes = 171e6, kLink = 25.8e-3 / kBytes;
    const auto cpu = [&](int rows) { return (rows == 1 ? 13.25 : rows == 4 ? 32.27 : rows == 8 ? 64.94 : 137.9) * 1e-3 / kBytes; };
    {
        const MlpPace fresh;
        check(fresh.cpu_byte(4) == 0, "nothing timed, no time");
        check(fresh.way(4, kLink) == MlpPace::kBoth, "nothing timed: both, the first MLP shows the CPU's time");
    }
    {   // single rows only, as before the first window: the other row counts by the first guess
        MlpPace p;
        for (int i = 0; i < 40; ++i) p.cpu_took(1, cpu(1));
        check(p.timed(1) == cpu(1) && p.timed(4) == 0, "a row count is timed by its own MLPs");
        check(std::fabs(p.cpu_byte(4) / cpu(1) - (1 + 3 * MlpPace::kFurther)) < 1e-9, "further rows by the first guess");
        check(p.way(2, kLink) == MlpPace::kBoth && p.way(4, kLink) == MlpPace::kBoth, "windows of 2 and 4 rows: both");
        check(p.way(16, kLink) == MlpPace::kLink, "a window of 16 rows: the link alone, without one MLP on the CPU");
        // the row counts timed set the line: 16 rows cost what they cost
        for (int i = 0; i < 12; ++i) p.cpu_took(4, cpu(4));
        const double at8 = p.cpu_byte(8), at16 = p.cpu_byte(16);
        check(at8 > 0.8 * cpu(8) && at8 < 1.2 * cpu(8), "8 rows from 1 and 4, within a fifth");
        check(at16 > 0.7 * cpu(16) && at16 < 1.3 * cpu(16), "16 rows from 1 and 4, within three tenths");
        check(p.way(16, kLink) == MlpPace::kLink && p.way(3, kLink) == MlpPace::kBoth, "the ways by the line");
        p.forget(4);
        check(p.timed(4) == 0 && p.cpu_byte(4) > 0, "a forgotten row count comes from the line");
    }
    {   // windows first (a server that drafts from the start): a single row is not dearer than they are
        MlpPace p;
        for (int i = 0; i < 12; ++i) p.cpu_took(16, cpu(16));
        check(p.cpu_byte(1) > 0 && p.cpu_byte(1) < p.cpu_byte(8) && p.cpu_byte(8) < cpu(16), "fewer rows cost less");
        check(p.way(16, kLink) == MlpPace::kLink, "16 rows timed: the link alone");
    }
    {   // a link four times as fast takes the windows; one four times as slow leaves the CPU its part in every one
        MlpPace p;
        for (const int rows : {1, 4, 8, 16})
            for (int i = 0; i < 12; ++i) p.cpu_took(rows, cpu(rows));
        check(p.way(4, kLink / 4) == MlpPace::kLink && p.way(8, kLink / 4) == MlpPace::kLink, "a fast link takes 4 and 8 rows");
        check(p.way(8, kLink) == MlpPace::kBoth, "8 rows at 2.5 copies' time: both");
        check(p.way(16, kLink * 4) == MlpPace::kBoth, "a slow link leaves the CPU its part in 16 rows");
        // the time both need is never above the link's where both is the answer
        for (int rows = 2; rows <= MlpPace::kMost; ++rows) {
            const double c = p.cpu_byte(rows);
            check(c > 0 && (p.way(rows, kLink) == MlpPace::kLink || std::fmax(c * kLink / (c + kLink), c / 3) < kLink), "both only where it is quicker");
            check(rows == 2 || c >= p.cpu_byte(rows - 1) || p.timed(rows - 1) > 0 || p.timed(rows) > 0, "the line does not fall");
        }
    }
    if (failed == 0) std::printf("ok\n");
    return failed != 0;
}
