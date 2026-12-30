// include/basalt/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window? And for a
// drafter that states each draft's chance, how many of its drafts?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times: a scale that follows every round times a base per window size that follows that size's rounds (sizes not
// measured lately are inferred from the ones that were, or scaled by a prior shape), so the policy adapts to the
// machine and the context length, and the costs of sizes not taken lately move with the ones taken. A price can be
// wrong for good (a server's first windows run slow, and a dear price stops the windows that would correct it), so
// after a long time without a window one of two rows is tried again, ever more rarely while it finds the old price. It only chooses which drafts to verify: the output is unchanged.
//
// A drafter that makes all its drafts in one pass and states each one's chance of acceptance (a block drafter with a
// confidence head) lets the window be chosen after the drafts are known, from the same costs:
//
//   drafter E(t) = 1 + q(c_0) + q(c_0) q(c_1) + ... (t - 1 terms), q = the acceptance rate of drafts whose stated chance
//           was about c (decayed counts per chance bin, the stated chance as the prior), at the measured cost of t
//
// and the window is the t with the most E(t) per millisecond. A row costs what it costs on this machine (more distinct
// experts on the CPU with every row where RAM holds many), so a window grows only where its drafts pay.
//
// A window that loses a draft can take longer than one that keeps them all: a recurrent state goes back, and the lost rows
// used experts no other row needs. With a model's own prices and a gain asked for, that part is learned apart and weighed
// with the chance that the window breaks off.
//
// The drafter's own time is a round's too, so a window of one row after drafting still costs more than a round with no
// drafter at all. Whether to draft at all is weighed on whole rounds: tokens committed per ms over rounds that verified
// the drafter's drafts and drafted again, against one token per ms of a plain round. Drafting is the default; plain
// rounds are measured in a short probe; when drafting loses it pauses for a stretch (doubling while it keeps losing),
// then drafts a short probe to measure itself again. Untimed policies always draft. A drafter whose context waits
// while it rests can ask for a gain: see the constructor.
#pragma once

#include <array>
#include <span>
#include <cstdint>

namespace basalt::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 32;
    static constexpr int kBuckets = 4;

    /// `timed` false: round times are not read, every round costs the prior shape of its size, so the picks follow the
    /// drafts' outcomes alone (the same tokens give the same windows on every run). `off_card_share` in [0, 1] blends the
    /// unmeasured prior from resident GPU Tensor Core scaling (0) to CPU-spilled MoE scaling (1).
    /// `gain`: drafting goes on only while its rounds give 1 + gain times the tokens per ms of plain rounds. A plain
    /// round is then timed again from time to time (a start's slow rounds must not stand for good), a
    /// drafting phase is judged by all its rounds and ends when it is behind them, and every reply begins as a probe.
    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true, double off_card_share = 1.0, double gain = 0.0);

    /// Above `rows` a runtime's kernels take whole tiles, and the widths between cost nearly what the next one does: only 8, 16 and 32
    /// rows are taken there. On a machine where a row costs a token such a window loses much, so it is not found out by losing: until
    /// it has been timed twice it is tried only where its drafts promise nearly all of it, its rounds are its price as they are, and
    /// one dearer for its tokens than a window of `rows` is timed again only after a wait that doubles.
    void whole_tiles_above(int rows) { every_ = rows; }
    /// A model that knows its kernels' prices for this file and card: for a window of t = 1 .. check.size() rows, what its check costs
    /// and what a drafted step carries besides (the drafter's pass), in any one unit. The first request then prices every width by
    /// it: a width not timed yet costs what the nearest timed one does times the shape between them, no width is tried only to
    /// learn its price, and plain rounds are not timed apart, as the shape says what one costs beside a drafted step.
    void shape(std::span<const double> check, std::span<const double> rest);
    bool priced() const { return shaped_; }   // whether shape() gave it a model's prices
    /// For a log of the steps: why the last window() or choose_window() took a width that was not its best by price ('w': one row
    /// past it, to learn its price; 'f': a lookup's whole proposal, for the same; 'o': old prices are tried again; 0: by price),
    /// and why draft_next() last said no ('p': plain rounds are timed; 'r': drafting was behind them and rests).
    char probed() const { return probed_; }
    char plain_why() const { return probing_plain_ ? 'p' : 'r'; }
    /// The drafts to ask for where a loop would ask for `n` of a drafter and a window has room for `most`. With whole tiles: those of a
    /// window up to `rows`, as a drafter's further rows cost time too, or a tile's once the last windows kept every row they had.
    /// With a model's own prices: at least the drafts of the widest window that pays when every draft holds. Where a row costs a
    /// quarter of a token or more by them, long windows are rare: two more than the last window kept, if `kept` says how many.
    int drafts(int n, int most, int kept = -1);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    /// `sampled` (here and below): the copy's outcomes are those of requests that sample (temperature above 0). A greedy
    /// copy breaks off less often, so the two keep counts of their own and neither expects the other's acceptance.
    Pick choose(int t_mtp, int lookup_k, int match, bool sampled = false) const;
    /// A new reply begins, another text: copies that held in the last one promise little for it. A match length whose counts
    /// promise more than its prior keeps the weight of two windows of them; one that failed keeps its counts.
    void new_reply();
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms, bool sampled = false);

    /// A lookup proposal the drafter's window was preferred to: its `k` tokens beside the `n` that window committed, up to
    /// the first that differs. A rate that learned from the lookup's own windows alone would stand still after a miss: the
    /// drafter then runs before every window, and its drafts, as good in a copy, keep the lookup out. Not for a proposal
    /// whose first token was not the drafter's: the policy was not asked about it.
    void observe_unused(const int32_t* copy, int k, const int32_t* kept, int n, int match, bool sampled = false);

    /// A drafter with stated chances: the window (1 + up to `n` drafts) with the most expected tokens per ms.
    int window(const float* chance, int n) const;
    /// Whether window(chance, n) can hold draft `j` (from 0) when only the chances of drafts 0..j are known: the later
    /// ones are taken at the best rate a stated chance can have. False means every window of those drafts leaves draft j
    /// out, so a drafter that makes its drafts in turn can stop before it.
    bool may_verify(const float* chance, int j, int n) const;
    /// The same drafter's window against a lookup proposal of `lookup_k` tokens behind a match of `match`: the lookup
    /// window when its expected tokens per ms beat the drafter's best by the margin.
    Pick choose_window(const float* chance, int n, int lookup_k, int match, bool sampled = false) const;
    /// After such a window: the chances of its t - 1 drafts, the drafts accepted, and the round's time.
    void observe_window(const float* chance, int t, int accepted, double round_ms);
    /// A window whose time is not its own (a batch's): only what its drafts' chances turned out to be worth.
    void observe_chances(const float* chance, int t, int accepted);
    /// Only the round's time for window size `t` (e.g. a grammar-modified window whose drafts were not all the drafter's).
    void observe_cost(int t, double round_ms);

    /// Whether the drafter runs after this window (a decode loop asks once a round, before it would launch it).
    bool draft_next();
    /// After a timed round: whether its window verified the drafter's drafts (`verified`), whether the drafter ran after it
    /// (`drafted`), its rows, the tokens it committed and its time. `after_ms`: the part of that time the drafter run after
    /// it took, where the loop times it; a round of one row without drafts then tells what a plain round costs although
    /// the drafter followed it, as a reply's first round does.
    void observe_round(bool verified, bool drafted, int t, int tokens, double round_ms, double after_ms = 0.0);
    double drafting_rate() const { return d_ms_ > 0 ? d_tok_ / d_ms_ : 0.0; }   // tokens per ms of drafted rounds
    double plain_rate() const;                                                 // tokens per ms of plain rounds

    double lookup_rate(int match, bool sampled = false) const;   // current q for a match length
    double chance_rate(float chance) const;   // current q for a draft stated at `chance`
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens

private:
    static constexpr int kChanceBins = 9;
    static int bucket(int match);
    static int chance_bin(float chance);
    double best_rate() const;              // the highest q any stated chance gets
    bool unmeasured(int t) const;          // a size measured too few times, or too long ago, to trust its cost
    bool recent(int t) const;              // measured within the last rounds
    double base(int t) const;              // a size's cost relative to the scale, measured or inferred
    double line(int t, bool lately) const;   // t's base on the line through two other (recent) sizes; < 0 without them
    bool plain_due() const;                // no round of one row was timed lately: the next one is, before a lookup window
    bool retry_due() const;                // no window above one row for so long that one is tried again
    double fresh_pair_ms() const;          // two rows at the price the sizes measured lately imply
    bool retry_pays(float chance) const;   // a retry is due and one draft stated at `chance` would pay at that price
    double window_ms(int t, double whole) const;   // the expected time of a window of t rows that keeps them all with chance `whole`
    double unbroken_ms(int t, double round_ms);    // a window that broke off: learns what that costs, and returns its time without it
    double mtp_tokens(int t) const;
    Pick lookup_over(int t, double rate, int lookup_k, int match, bool sampled) const;   // the lookup window, if it beats `rate` at t
    double drafter_tokens(const float* chance, int t) const;               // expected tokens of a drafter window of t

    bool offered(int t, int most, double e) const;   // a width to weigh, where `most` rows can be had and `e` tokens are expected of t
    void observe_tile(int t, double round_ms);
    bool dear_tile(int t) const;                     // timed, and dearer for its tokens than a window of every_

    int max_t_;
    int every_ = kMaxT;                                    // up to here every width is taken
    std::array<long, kMaxT + 1> rest_{};                   // of a width above: the rounds its price stands, at least kStale
    int whole_ = 0;                                        // windows of every_ rows or more in a row that kept all of them
    bool asked_ = false, asked_next_ = false;              // a tile's drafts were asked for: for this window, for the next
    double margin_;
    double gain_;
    bool timed_;
    std::array<double, kMaxT + 1> shape_{};
    bool shaped_ = false;                                  // shape_ is the model's own
    bool dear_rows_ = false;                               // and a further row costs a good part of a token by it
    double plain_share_ = 1.0;                             // a plain round's part of a drafted step of one row
    mutable char probed_ = 0;
    double scale_ = 0.0;                                   // round ms = scale x base(size)
    std::array<double, kMaxT + 1> base_{}, base_n_{};      // by window size; rounds behind it
    std::array<long, kMaxT + 1> seen_{};                   // the round each size was last measured
    double lost_ = 0.0, lost_n_ = 0.0;                     // what a window that loses a draft takes beyond a whole one, relative to the scale; those timed
    long round_ = 0;
    long windows_at_ = 0;                                  // the round a window above one row was last measured
    long retry_wait_;                                      // rounds without one before a retry; doubles while retries agree
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    struct LookupCount { std::array<double, kBuckets> ok{}, bad{}; };   // lookup drafts accepted / windows cut short, decayed
    LookupCount lookups_[2]{};                             // of greedy requests, of sampled ones
    std::array<double, kChanceBins> c_ok_{}, c_n_{};       // drafter drafts accepted / tested, by stated chance, decayed
    // drafting against plain rounds
    double d_tok_ = 0.0, d_ms_ = 0.0;                      // EMAs: drafted rounds' tokens and ms
    int d_n_ = 0;                                          // rounds behind them (since the last reset of their phase)
    std::array<double, 5> p_last_{};                       // the last plain rounds' ms
    double p_ms_ = 0.0;                                    // their median
    int p_n_ = 0;                                          // plain rounds timed
    long p_at_ = -1;                                       // the regime round plain rounds were last measured
    long regime_round_ = 0;
    bool drafting_ = true, probing_plain_ = false;
    int left_ = 0;                                         // rounds left in the current phase
    int pause_ = 0;                                        // the next plain stretch's length
    bool probe_ = false;                                   // with a gain asked for: drafting began again, or a reply did
    int probe_at_ = 0;                                     // the rounds after which that is judged
    double probe_tok_ = 0.0, probe_ms_ = 0.0;              // the drafting phase's tokens and ms so far
    int probe_n_ = 0;
};

/// How wide one request may copy where a wide copy has to be earned (earned()).
///
/// A copy is verified row by row against the pick of that row's own draw, so its width changes nothing in the output. It
/// only costs time: a sampled or constrained reply leaves its source sooner than a greedy one, and the rows behind that
/// point were run for nothing; and a model that states its prices (DraftPolicy::priced) pays for a window above the
/// drafter's whether the copy holds or not. So the width starts at the neural window, doubles while copies hold, and
/// halves as soon as a wide one breaks off early, with a few rounds at the neural width behind it. The state is the
/// request's own: the policies above outlive requests and are shared by the slots. Any other request takes the full
/// width at once (SuffixDrafter::lookup_rows) and neither asks nor trains this.
class WideCopy {
public:
    static constexpr int kCooldown = 2;       // rounds at the neural width after a wide miss
    static constexpr int kSeriesMisses = 3;   // wide series that broke off in a row before the request proposes no more

    /// Whether the request's copies earn their width: it samples, a grammar constrains it, or the model states prices.
    static constexpr bool earned(bool greedy, bool constrained, bool priced) { return !greedy || constrained || priced; }
    /// The widest window for a copy behind a match of `match` tokens. `neural`: the drafter's widest window; `lookup`: the
    /// verifier's. At most `neural` means no wide window.
    int cap(int neural, int lookup, int match) const;
    /// The same for a periodic series, which has no match length: three observed periods stand behind it. `priced`: the
    /// model states prices, and a series goes only as wide as the request's copies have.
    int series_cap(int neural, int lookup, bool priced = false) const;
    /// After a round: its rows `t` and the drafts accepted. `copied`: its drafts were a copy; `match`: the copy's match
    /// length, 0 for a series.
    void observe(int neural, int lookup, bool copied, int match, int t, int accepted);

private:
    int wide_cap_ = 0;        // the width reached so far (0: the neural one)
    int wide_cooldown_ = 0;   // rounds left at the neural width
    int series_misses_ = 0;
};

/// How wide a copy goes in a session whose windows above the drafter's take a prompt's way (ModelSession::lookup_held): such a
/// window costs a fixed time and little more with each row, and one that breaks off is read twice, its kept rows again.
///
/// A copy that has held for s tokens is taken to hold for W more with the chance s / (s + W). The widths s / 2, s and 2 s are
/// weighed by the tokens they are expected to commit per millisecond, a break charged with the kept rows' second read, against
/// the measured rate of the copies in regular windows. The cost of a width is the line through the wide windows measured on
/// this machine; before two widths are measured it is taken as flat, and the first wide window is tried when the copy has held
/// for a quarter of the session's widest, however short the proposal, twice as long after each one that broke off. A
/// drafter's window whose drafts all held leaves the streak as it is. The streak is the reply's own; the times outlive it.
class HeldCopy {
public:
    /// The rows of the next copy window: `regular`, the window the policy chose, or a wider one up to `most`, what the
    /// proposal and the room allow. `widest`: the session's widest window, which the wait for the first wide one goes by.
    int width(int regular, int most, int widest) const;
    /// After a round: whether its drafts were a copy, its rows `t` (wide above `regular`), the drafts accepted and its time
    /// (0: not timed, which widens nothing).
    void observe(bool copied, int regular, int t, int accepted, double round_ms);
    void new_reply() { streak_ = cut_ = wait_ = 0; }

    int streak() const { return streak_; }
    double cost_ms(int rows) const;   // of a wide window that holds; 0 before one was measured

private:
    static constexpr int kMostWait = 256;  // a copy that held this long is tried wide whatever broke off before it
    int streak_ = 0;                       // copied tokens accepted in a row
    int tried_ = 0;                        // wide windows that broke off before one was measured
    int cut_ = 0;                          // wide windows that broke off in a row, in this reply
    int wait_ = 0;                         // from the second of them: the copy that must hold before the next wide window
    double tok_ = 0.0, ms_ = 0.0;          // regular copy rounds: decayed sums of their tokens and time
    double n_ = 0.0, w_ = 0.0, t_ = 0.0, ww_ = 0.0, wt_ = 0.0;   // wide windows that held: decayed sums for the line
};

}  // namespace basalt::spec
