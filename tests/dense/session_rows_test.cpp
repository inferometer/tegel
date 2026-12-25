// tests/dense/session_rows_test.cpp - the rows a dense session offers for a prompt's tail are rows its windows take: on the
// old-GPU backend path one, so the server never folds a tail there. Host only: no window runs.
#include "dense/backend_plan.hpp"
#include "dense/session_internal.hpp"
#include "program/serve/prompt_window.hpp"

#include <cstdio>
#include <memory>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

/// Whether the server gives a tail of `rows` tokens past the turn checkpoint to the first decode window.
bool folds(const basalt::dense::Session& s, int rows) {
    constexpr int64_t kTurn = 100;
    const int64_t n = kTurn + rows;
    return basalt::program::serve::tail_in_first_window(kTurn, kTurn, n - 1, n, s.first_window_rows());
}
}  // namespace

int main() {
    using namespace basalt;
    dense::Model old_gpu;
    old_gpu.backend = std::make_unique<dense::backend_detail::ModelPlans>();
    dense::Session session(old_gpu);
    bool any = false;
    for (int rows = 1; rows <= 2 * dense::kWindow; ++rows) any = any || folds(session, rows);
    check(!any, "the backend path: no tail is folded");
    const int32_t tokens[2] = {1, 2};
    model::DecodeRequest window;
    window.tokens = tokens;
    window.n_tokens = 2;
    check(!session.decode_window(window).ok(), "the backend path: a window of two rows is refused");

    dense::Model upstream;
    dense::Session folding(upstream);
    check(folds(folding, 2) && folds(folding, folding.first_window_rows()) && !folds(folding, folding.first_window_rows() + 1),
          "the other path: a tail that fits the window is folded");
    return failures == 0 ? 0 : 1;
}
