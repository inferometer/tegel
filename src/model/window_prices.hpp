// src/model/window_prices.hpp - what a decode step costs by the rows of its window, timed on a loaded conversation.
#pragma once

#include "model/conversation_session.hpp"

#include <functional>
#include <string>
#include <vector>

namespace basalt::model {

/// A step's times for ModelSession::window_shape(): `check[t - 1]` is a window of t rows, `draft` the drafter's pass.
struct WindowPrices {
    std::vector<double> check;   ///< ms, from one row on; empty: not timed
    double draft = 0.0;          ///< ms
    std::vector<double> more;    ///< what else the model learned from the timed windows, in its own order
    double seconds = 0.0;        ///< what the timing took
    double apart = 0.0;          ///< the most a width's times lie apart, as a share of the fastest one
    bool kept = false;           ///< they stand in the file: read from it (`seconds` 0), or timed now and written there

    /// As window_shape() gives them: a drafted step carries the drafter's pass.
    int shape(double* check_out, double* rest_out, int n) const;
};

/// Times windows of up to `widest` rows with the model's own feed() behind a short prompt of made-up tokens, and its draft()
/// when it has a drafter, then resets the conversation. Some widths are timed, `times` times each, and the middle time counts
/// (of two the faster one); the widths between them lie on straight lines: neighbours where a kernel may change its form are
/// both timed. Where a step's time goes by its tokens, as with experts off the card, two times are too few. False: c.error().
bool time_windows(Conversation& c, int widest, WindowPrices& out, int times = 2);

/// Prices kept in a text file from one start to the next, a line for each `of`: the words for all that the times depend on (the
/// model file, the cards and their limits, the program, where the model's parts lie). read: false where no whole line of this `of`
/// and `widest` rows stands there; a damaged line counts as none. write: replaces the line of `of`, and the oldest beyond kKeptLines.
constexpr int kKeptLines = 32;
bool read_prices(const std::string& file, const std::string& of, int widest, WindowPrices& out);
bool write_prices(const std::string& file, const std::string& of, const WindowPrices& prices);

/// read_prices(), else time_windows() and write_prices(). An empty `file` times always. A model that learns more from the timed
/// windows than their prices hands in `learned`: it fills `more` when they were timed (`read` false), and takes it back when the
/// file had it, false if it is not what this model fills in, which times them again. False: c.error().
bool window_prices(Conversation& c, int widest, const std::string& file, const std::string& of, WindowPrices& out,
                   const std::function<bool(std::vector<double>& more, bool read)>& learned = nullptr);

/// What a start's log says of them: read from the file, or timed and kept there or not.
std::string prices_text(const WindowPrices& prices, const std::string& file);

}  // namespace basalt::model
