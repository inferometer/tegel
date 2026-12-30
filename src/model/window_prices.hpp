// src/model/window_prices.hpp - what a decode step costs by the rows of its window, timed on a loaded conversation.
#pragma once

#include "model/conversation_session.hpp"

#include <vector>

namespace basalt::model {

/// A step's times for ModelSession::window_shape(): `check[t - 1]` is a window of t rows, `draft` the drafter's pass.
struct WindowPrices {
    std::vector<double> check;   ///< ms, from one row on; empty: not timed
    double draft = 0.0;          ///< ms
    double seconds = 0.0;        ///< what the timing took
    double apart = 0.0;          ///< the most a width's times lie apart, as a share of the fastest one

    /// As window_shape() gives them: a drafted step carries the drafter's pass.
    int shape(double* check_out, double* rest_out, int n) const;
};

/// Times windows of up to `widest` rows with the model's own feed() behind a short prompt of made-up tokens, and its draft()
/// when it has a drafter, then resets the conversation. Some widths are timed, `times` times each, and the middle time counts
/// (of two the faster one); the widths between them lie on straight lines: neighbours where a kernel may change its form are
/// both timed. Where a step's time goes by its tokens, as with experts off the card, two times are too few. False: c.error().
bool time_windows(Conversation& c, int widest, WindowPrices& out, int times = 2);

}  // namespace basalt::model
