// src/spec/draft_policy.cpp - see include/basalt/spec/draft_policy.hpp.
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <utility>

namespace basalt::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only below the smallest measured size or
// while a single size is measured (two measured sizes give the cost of a row; measured round times replace both).
// `kShape` sits on the CPU-spilled MoE curve; `kResidentRow` is the flatter Tensor Core slope when all weights stay on card.
constexpr double kShape[] = {0.0,  1.0,  1.35, 1.7,  2.05, 2.45, 2.85, 3.25, 3.6,  3.95, 4.3,
                             4.65, 5.0,  5.35, 5.7,  6.05, 6.4,  6.75, 7.1,  7.45, 7.8,  8.15,
                             8.5,  8.85, 9.2,  9.55, 9.9,  10.25, 10.6, 10.95, 11.3, 11.65, 12.0};
static_assert(sizeof(kShape) / sizeof(kShape[0]) == DraftPolicy::kMaxT + 1, "kShape must cover 0..kMaxT");
constexpr double kResidentRow = 0.14;
constexpr double kDearRow = 0.25;     // of a round of one row: from here on a drafter's whole block is not asked for (drafts)
// A round's cost is scale x base(size): the scale follows every round fast (the context grows, the tiers move, a
// request's first windows run cold), each size's base follows its own rounds slowly, so the costs of sizes not taken
// lately move with the ones taken
constexpr double kScaleAlpha = 0.2;
constexpr double kCostAlpha = 0.1;    // EMA weight of a size's new base
// A size's first rounds start from the base the other sizes imply, worth this many rounds: one cold round (a
// request's first windows run with the tiers still settling) cannot rule a size out
constexpr double kBasePrior = 3.0;
// Rounds after which a size's base is from another time (a cold start's, a past fixture's): the sizes measured since
// stand in for it until it is measured again, so a size measured dear once is not ruled out for good
constexpr long kStale = 64;
// A price can be wrong for good: a server's first windows run slow, and a dear price keeps the windows that would
// correct it from being taken. So after kRetryFirst rounds without a window above one row, one of two rows is tried
// again. The wait doubles to kRetryMost while the retry finds the old price, so where a row really costs a token the
// retries end at one lost round in about 1000; a retry that comes out cheaper by kCheaper replaces the old measurement
// (it was from another time), and with any other price than the old one the wait starts over.
constexpr long kRetryFirst = 4 * kStale, kRetryMost = 1024;
constexpr double kCheaper = 0.8;
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr double kWholePromise = 0.8;    // the share of a window above every_ that must be expected before its price is known
constexpr double kTileTrials = 2.0;       // the rounds that make its price
constexpr int kWholeRuns = 3;             // the windows in a row that must have kept every row before a drafter is asked for a tile's drafts
constexpr double kKeptN = 2.0;   // what a new reply keeps of counts better than the prior (new_reply)
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// Stated chances: the bins' upper edges. A confidence head is best near 1, where long windows are decided, so the bins
// are finest there. Each bin starts from the stated chance, worth kChancePriorN tested drafts.
constexpr float kChanceEdge[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
constexpr double kChanceDecay = 0.98;
constexpr double kChancePriorN = 10.0;
constexpr double kProbeChance = 0.85;   // the joint chance at which a drafter window one row past the best is probed
// Drafting against plain rounds: the EMA weight of a round, the rounds a phase measures before it is judged, and the
// plain stretch's length (doubling from the first while drafting keeps losing). A plain round's price is the median of
// the last ones timed, from kPlainKnown of them on (a first round after a prompt can be slow); until then one round at
// a time stays plain, kPlainGap drafted rounds apart. One is timed again after kPlainStale rounds unless drafting
// returns kPlainSure times their rate.
constexpr double kRoundAlpha = 0.2;
constexpr int kProbeRounds = 8;
constexpr int kDraftStretch = 64;
constexpr int kPauseFirst = 16, kPauseMost = 256;
constexpr long kPlainStale = 512;
constexpr int kPlainKnown = 3, kPlainGap = 2;
constexpr double kPlainSure = 1.5;
constexpr double kLostAlpha = 0.05, kLostPrior = 2.0;   // the EMA weight of a window that broke off, and the rounds that costing nothing more is worth at first
constexpr double kFarBehind = 0.9;   // of the plain rate: below it half a probe is enough to end it

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, double off_card_share, double gain)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), gain_(gain), timed_(timed), retry_wait_(kRetryFirst) {
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0] = 0.0;
    shape_[1] = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
        const double res = 1.0 + kResidentRow * (double) (t - 1);
        shape_[t] = (1.0 - w) * res + w * kShape[t];
    }
}

void DraftPolicy::shape(std::span<const double> check, std::span<const double> rest) {
    const int n = static_cast<int>(std::min<size_t>({check.size(), rest.size(), kMaxT}));
    if (n < 1 || check[0] + rest[0] <= 0.0) return;
    const std::array<double, kMaxT + 1> prior = shape_;
    for (int t = 1; t <= kMaxT; ++t) {
        const int u = std::min(t, n);   // past the model's table: its last width, and on from there as the prior grows
        shape_[t] = (check[u - 1] + rest[u - 1]) / (check[0] + rest[0]) * prior[t] / prior[u];
    }
    plain_share_ = check[0] / (check[0] + rest[0]);
    dear_rows_ = n > 1 && check[n - 1] - check[0] >= kDearRow * (n - 1) * check[0];
    shaped_ = true;
}

double DraftPolicy::plain_rate() const {
    if (p_n_ >= kPlainKnown) return 1.0 / p_ms_;
    return shaped_ && scale_ > 0 ? 1.0 / (cost_ms(1) * plain_share_) : 0.0;
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

// measured fewer than kProbes times since it was new, or not for a long while
bool DraftPolicy::unmeasured(int t) const { return base_n_[t] < kBasePrior + kProbes || !recent(t); }

int DraftPolicy::chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) ++b;
    return b;
}

double DraftPolicy::chance_rate(float chance) const {
    const int b = chance_bin(chance);
    const double c = std::clamp((double) chance, 0.0, 1.0);
    return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
}

// each bin's rate at its top edge (a chance of 1 in the last bin): no stated chance gets more
double DraftPolicy::best_rate() const {
    double hi = 0.0;
    for (int b = 0; b < kChanceBins; ++b) {
        const double top = b < kChanceBins - 1 ? (double) kChanceEdge[b] : 1.0;
        hi = std::max(hi, (c_ok_[b] + kChancePriorN * top) / (c_n_[b] + kChancePriorN));
    }
    return hi;
}

double DraftPolicy::lookup_rate(int match, bool sampled) const {
    const LookupCount& n = lookups_[sampled ? 1 : 0];
    const int b = bucket(match);
    return (n.ok[b] + kPriorN * kPriorQ[b]) / (n.ok[b] + n.bad[b] + kPriorN);
}

bool DraftPolicy::offered(int t, int most, double e) const {
    if (t <= every_) return true;
    if (t > most) return false;
    if (shaped_) return (t & (t - 1)) == 0 || t == most;   // the model's prices say what a tile costs, also one that the proposal does not fill
    if ((t & (t - 1)) != 0) return false;
    const bool known = base_n_[t] >= kTileTrials && round_ - seen_[t] <= std::max(rest_[t], kStale);
    return known || e >= kWholePromise * t;
}

bool DraftPolicy::dear_tile(int t) const {
    return base_n_[t] >= kTileTrials && round_ - seen_[t] <= std::max(rest_[t], kStale) && base_[t] / t >= base(every_) / every_;
}

int DraftPolicy::drafts(int n, int most, int kept) {
    if (every_ >= kMaxT || most < every_) {
        if (!shaped_) return n;
        if (dear_rows_ && kept >= 0) return std::min(kept + 2, most);
        // every draft that a window can pay for at the model's prices if all of them hold, whatever the last window took
        int widest = 1;
        double best = 1.0 / cost_ms(1);
        for (int t = 2; t <= std::min(most + 1, max_t_); ++t)
            if (const double r = t / cost_ms(t); r > best * (1.0 + margin_)) best = r, widest = t;
        return std::max(n, widest - 1);
    }
    int tile = every_;
    while (2 * tile <= std::min(most + 1, max_t_)) tile *= 2;
    asked_next_ = n + 1 >= every_ && tile > every_ && whole_ >= kWholeRuns && !dear_tile(tile);
    return asked_next_ ? tile - 1 : std::min(n, every_ - 1);
}

bool DraftPolicy::recent(int t) const { return base_n_[t] > 0 && round_ - seen_[t] <= kStale; }

double DraftPolicy::base(int t) const {
    if (recent(t)) return base_[t];
    if (shaped_) {   // the nearest timed width and the model's shape from there: a step is no line
        for (const bool lately : {true, false}) {
            if (!lately && base_n_[t] > 0) return base_[t];
            for (int d = 1; d < kMaxT; ++d)
                for (const int u : {t - d, t + d})
                    if (u >= 1 && u <= kMaxT && base_n_[u] > 0 && (!lately || recent(u))) return base_[u] * shape_[t] / shape_[u];
        }
        return shape_[t];
    }
    // what stands in for t, best first: the line through sizes measured lately (the cost of a row now), t's own old
    // measurement, the line through any measured sizes, and only then one measured size scaled by the prior shape
    if (const double b = line(t, true); b > 0) return b;
    if (base_n_[t] > 0) return base_[t];
    if (const double b = line(t, false); b > 0) return b;
    for (const bool lately : {true, false})
        for (int d = 1; d < kMaxT; ++d)
            for (const int u : {t - d, t + d})
                if (u >= 1 && u <= kMaxT && base_n_[u] > 0 && (!lately || recent(u))) return base_[u] * shape_[t] / shape_[u];
    return shape_[t];
}

double DraftPolicy::line(int t, bool lately) const {
    // the measured sizes next to t: between two, the line through them; above the largest, its line on from the two
    // largest (the cost of a row on this machine)
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) continue;
        if (u < t) { below = lo; lo = u; }
        else { hi = u; break; }
    }
    if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * (double) (t - lo) / (double) (hi - lo);
    if (lo > 0 && below > 0)
        return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double) (lo - below)) * (double) (t - lo);
    return -1.0;
}

// Where every round has a match (a long copy) no round of one row is timed, the scale follows the windows alone, and a
// row that costs more than a token is never noticed: after kStale rounds without one, a round stays plain. Not with a
// model's prices, which say what a row costs beside the windows.
bool DraftPolicy::plain_due() const { return timed_ && !shaped_ && round_ > 0 && !recent(1); }

bool DraftPolicy::retry_due() const { return timed_ && windows_at_ > 0 && round_ - windows_at_ > retry_wait_; }

// two rows as the sizes measured lately price them, when the windows' own prices are old
double DraftPolicy::fresh_pair_ms() const { return (scale_ > 0 ? scale_ : 1.0) * base(1) * shape_[2]; }

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0 ? scale_ : 1.0) * base(t);       // before any round: the prior shape
}

double DraftPolicy::window_ms(int t, double whole) const { return cost_ms(t) + (1.0 - whole) * lost_ * (scale_ > 0 ? scale_ : 1.0); }

double DraftPolicy::unbroken_ms(int t, double round_ms) {
    if (!shaped_ || gain_ <= 0.0 || !timed_ || round_ms <= 0.0 || scale_ <= 0.0) return round_ms;
    lost_n_ += 1.0;
    lost_ += std::max(kLostAlpha, 1.0 / (lost_n_ + kLostPrior)) * (round_ms / scale_ - base(t) - lost_);
    lost_ = std::max(lost_, 0.0);
    return std::max(round_ms - lost_ * scale_, 0.5 * round_ms);
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

void DraftPolicy::new_reply() {
    if (gain_ > 0.0 && !drafting_ && !probing_plain_) left_ = 0;   // another text may draft well: its first rounds probe
    if (gain_ > 0.0 && drafting_ && !probe_) {                     // or badly: its first rounds are watched, a probe's length of them
        probe_ = true;
        probe_at_ = kProbeRounds;
        probe_tok_ = probe_ms_ = 0.0;
        probe_n_ = 0;
    }
    for (LookupCount& n : lookups_)
        for (int b = 0; b < kBuckets; ++b) {
            const double all = n.ok[b] + n.bad[b];
            if (all <= kKeptN || n.ok[b] <= kPriorQ[b] * all) continue;
            n.ok[b] *= kKeptN / all;
            n.bad[b] *= kKeptN / all;
        }
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match, bool sampled) const {
    const int t = std::clamp(t_mtp, 1, max_t_);
    probed_ = 0;
    if (lookup_k <= 0) {
        Pick p;
        p.t = t;
        return p;
    }
    return lookup_over(t, mtp_tokens(t) / cost_ms(t), lookup_k, match, sampled);
}

DraftPolicy::Pick DraftPolicy::choose_window(const float* chance, int n, int lookup_k, int match, bool sampled) const {
    Pick p;
    p.t = window(chance, n);
    if (lookup_k <= 0) return p;
    double whole = 1.0;
    for (int i = 0; i + 1 < p.t; ++i) whole *= chance_rate(chance[i]);
    return lookup_over(p.t, drafter_tokens(chance, p.t) / window_ms(p.t, whole), lookup_k, match, sampled);
}

double DraftPolicy::drafter_tokens(const float* chance, int t) const {
    double e = 1.0, all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(chance[i]);
        e += all;
    }
    return e;
}

// `base`: the expected tokens per ms of the window of t the drafter would run
DraftPolicy::Pick DraftPolicy::lookup_over(int t, double base, int lookup_k, int match, bool sampled) const {
    Pick p;
    p.t = t;
    if (t == 1 && plain_due()) return p;   // no drafter window to keep: a round of one row
    const double q = lookup_rate(match, sampled);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        if (!offered(k + 1, std::min(lookup_k, max_t_ - 1) + 1, e)) continue;
        const double r = e / window_ms(k + 1, qi);
        if (r > best) { best = r; best_t = k + 1; }
    }
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet (or not for long), it is tried (verification keeps the output; only the one
    // round's speed is at stake)
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (!shaped_ && t_full > p.t && t_full <= every_ && unmeasured(t_full) && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
        probed_ = 'f';
        return p;
    }
    // prices that are old are tested again with one window of two rows, whatever q is, if it would pay at today's price
    if (p.t < 2 && max_t_ >= 2 && retry_due() && (1.0 + q) / fresh_pair_ms() > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = 2;
        probed_ = 'o';
    }
    return p;
}

bool DraftPolicy::retry_pays(float chance) const {
    return retry_due() && (1.0 + chance_rate(chance)) / fresh_pair_ms() > 1.0 / cost_ms(1);
}

int DraftPolicy::window(const float* chance, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        if (!offered(t, most, e)) continue;
        const double r = e / window_ms(t, all);
        if (r > best) { best = r; best_t = t; }
    }
    // as for lookup windows: a size whose cost is only guessed (or old) is tried a few times when its drafts are
    // likely accepted, so a guessed or stale cost cannot keep the window from ever growing
    probed_ = 0;
    if (!shaped_ && best_t < std::min(most, every_) && unmeasured(best_t + 1)) {
        double joint = 1.0;
        for (int i = 0; i < best_t; ++i) joint *= chance_rate(chance[i]);
        if (joint >= kProbeChance) ++best_t, probed_ = 'w';
    }
    if (best_t == 1 && most >= 2 && retry_pays(chance[0])) best_t = 2, probed_ = 'o';   // old prices: see kRetryMost
    return best_t;
}

// window()'s choice with draft j's chance known and the later ones at best_rate(): the windows without draft j are
// priced exactly; one with it wins only above them (E grows with every chance), or by the probe one row past t = j + 1
bool DraftPolicy::may_verify(const float* chance, int j, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    if (j < 0 || j + 2 > most) return false;
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= j + 1; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        if (!offered(t, most, e)) continue;
        const double r = e / window_ms(t, all);
        if (r > best) { best = r; best_t = t; }
    }
    const double hi = best_rate();
    double joint = all * chance_rate(chance[j]);
    for (int t = j + 2; t <= most; ++t) {
        all *= t == j + 2 ? chance_rate(chance[j]) : hi;
        e += all;
        if (offered(t, most, e) && e / window_ms(t, all) > best) return true;
    }
    if (!shaped_ && best_t == j + 1 && j + 2 <= every_ && unmeasured(j + 2) && joint >= kProbeChance) return true;
    return j == 0 && best_t == 1 && retry_pays(chance[0]);
}

void DraftPolicy::observe_window(const float* chance, int t, int accepted, double round_ms) {
    observe_chances(chance, t, accepted);
    observe(false, t, accepted, 0, round_ms);
}

void DraftPolicy::observe_chances(const float* chance, int t, int accepted) {
    // drafts 0..accepted-1 were accepted given their prefix and draft `accepted` (if the window had it) was not; the
    // drafts after it were never tested
    const int tested = std::min(t - 1, accepted + 1);
    for (int i = 0; i < tested; ++i) {
        const int b = chance_bin(chance[i]);
        c_ok_[b] = kChanceDecay * c_ok_[b] + (i < accepted ? 1.0 : 0.0);
        c_n_[b] = kChanceDecay * c_n_[b] + 1.0;
    }
}

void DraftPolicy::observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) round_ms = shape_[t];
    if (round_ms > 0 && t > every_ && scale_ > 0) return observe_tile(t, round_ms);
    if (round_ms > 0) {
        if (scale_ <= 0) scale_ = round_ms / shape_[t];          // the first round sets the scale
        const bool retry = t > 1 && retry_due();                 // the first window after a long time without one
        if (!recent(t)) {                                        // new, or measured too long ago: start over from
            base_[t] = base(t);                                  // what the other sizes imply
            base_n_[t] = kBasePrior;
        }
        if (retry) {
            const double now = round_ms / scale_, old = base_[t];
            if (now < kCheaper * old) base_[t] = now;
            const bool same = now >= kCheaper * old && now * kCheaper <= old;
            retry_wait_ = same ? std::min(2 * retry_wait_, kRetryMost) : kRetryFirst;
        }
        if (t > 1) windows_at_ = round_;
        scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t] = (1.0 - w) * base_[t] + w * round_ms / scale_;
        base_n_[t] += 1.0;
        seen_[t] = round_;
    }
}

// A trial's round does not move the scale, which the narrow windows set; of two trials the faster is the price (one may be cold).
void DraftPolicy::observe_tile(int t, double round_ms) {
    if (base_n_[t] >= kTileTrials && round_ - seen_[t] > std::max(rest_[t], kStale)) base_n_[t] = 0.0;   // timed long ago: twice again
    const double now = round_ms / scale_;
    base_[t] = base_n_[t] == 0.0 ? now : base_n_[t] < kTileTrials ? std::min(base_[t], now) : base_[t] + kCostAlpha * (now - base_[t]);
    if (base_n_[t] >= kTileTrials) scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
    base_n_[t] += 1.0;
    seen_[t] = windows_at_ = round_;
    if (base_n_[t] == kTileTrials) rest_[t] = base_[t] / t > base(every_) / every_ ? std::clamp(2 * rest_[t], 2 * kStale, kRetryMost) : 0;
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms, bool sampled) {
    if (lookup && !match && t > kMaxT) return;   // a longer series says nothing about the cost at kMaxT
    t = std::clamp(t, 1, kMaxT);
    whole_ = accepted + 1 < t || (asked_ && t <= every_) ? 0 : whole_ + (t >= every_);   // a tile's drafts that no window took were not worth asking for
    asked_ = std::exchange(asked_next_, false);
    observe_cost(t, accepted + 1 < t ? unbroken_ms(t, round_ms) : round_ms);
    if (lookup) {
        if (!match) return;   // a series has no suffix match to train
        LookupCount& n = lookups_[sampled ? 1 : 0];
        const int b = bucket(match);
        n.ok[b] = kDecay * n.ok[b] + accepted;
        n.bad[b] = kDecay * n.bad[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

void DraftPolicy::observe_unused(const int32_t* copy, int k, const int32_t* kept, int n, int match, bool sampled) {
    const int most = std::min(k, n);
    if (match <= 0 || most <= 0) return;
    const auto held = std::mismatch(copy, copy + most, kept).first - copy;
    LookupCount& c = lookups_[sampled ? 1 : 0];
    const int b = bucket(match);
    c.ok[b] = kDecay * c.ok[b] + (double) held;
    c.bad[b] = kDecay * c.bad[b] + (held < most ? 1.0 : 0.0);
}

bool DraftPolicy::draft_next() {
    if (!timed_) return true;
    ++regime_round_;
    const double pl = plain_rate();
    // with a gain asked for: a probe ends early when it is far behind plain rounds (half a probe's rate is rough), and
    // a reply's first rounds or two probes' length of a stretch end drafting when they are behind at all
    const bool behind = gain_ > 0.0 && drafting_ && probe_n_ >= (probe_ ? probe_at_ : 2 * kProbeRounds) &&
                        probe_tok_ < (probe_n_ < kProbeRounds ? kFarBehind : 1.0) * pl * probe_ms_;
    if (probe_ && drafting_ && probe_at_ == kProbeRounds && probe_n_ >= probe_at_ && !behind) probe_ = false;   // a reply began well
    if (left_ > 0 && !behind) {
        --left_;
        return drafting_;
    }
    // a phase ended: judge it
    const bool d_known = d_n_ >= kProbeRounds / 2, p_known = p_n_ >= kPlainKnown || shaped_;
    // With a gain asked for, a drafting phase is judged by all its rounds: the last few, which the running rate is made
    // of, say on a text whose drafts nearly pay that it gains about every other time.
    const double d = gain_ > 0.0 && drafting_ && probe_n_ >= kProbeRounds / 2 ? probe_tok_ / probe_ms_ : drafting_rate();
    const bool rested = !drafting_ && !probing_plain_, was = drafting_;
    if (rested) {   // a plain stretch ended: draft a probe to measure drafting again
        drafting_ = true;
        d_n_ = 0;
        left_ = kProbeRounds;
    } else if (behind) {
        drafting_ = false;
        probing_plain_ = false;
        pause_ = pause_ == 0 ? kPauseFirst : std::min(2 * pause_, kPauseMost);
        left_ = pause_;
    } else if (!d_known) {
        drafting_ = true;
        left_ = kProbeRounds;
    } else if (probing_plain_ && !p_known) {   // one plain round was taken: drafted rounds before the next
        drafting_ = true;
        probing_plain_ = false;
        left_ = kPlainGap;
    } else if (!p_known || (!shaped_ && !probing_plain_ && regime_round_ - p_at_ > kPlainStale && (gain_ > 0.0 || d < kPlainSure * pl))) {   // time a plain round
        drafting_ = false;
        probing_plain_ = true;
        left_ = 1;
    } else if (d >= (1.0 + gain_) * pl) {
        drafting_ = true;
        probing_plain_ = false;
        if (!probe_) pause_ = 0;   // a probe that passed is not yet a stretch that paid: the next pause stays as long
        left_ = kDraftStretch;
    } else {
        drafting_ = false;
        probing_plain_ = false;
        pause_ = pause_ == 0 ? kPauseFirst : std::min(2 * pause_, kPauseMost);
        left_ = pause_;
    }
    probe_ = gain_ > 0.0 && !was && drafting_ && left_ == kProbeRounds;
    probe_at_ = kProbeRounds / 2;
    probe_tok_ = probe_ms_ = 0.0;
    probe_n_ = 0;
    if (left_ > 0) --left_;
    return drafting_;
}

void DraftPolicy::observe_round(bool verified, bool drafted, int t, int tokens, double round_ms, double after_ms) {
    if (!timed_ || round_ms <= 0.0) return;
    const auto ema = [](double& v, int n, double x) { v = n == 0 ? x : v + kRoundAlpha * (x - v); };
    if (verified && drafted) {
        ema(d_tok_, d_n_, (double) tokens);
        ema(d_ms_, d_n_, round_ms);
        ++d_n_;
        if (gain_ > 0.0) probe_tok_ += tokens, probe_ms_ += round_ms, ++probe_n_;
    } else if (!verified && t == 1 && (!drafted || after_ms > 0.0) && round_ms > after_ms) {
        p_last_[(size_t) p_n_++ % p_last_.size()] = round_ms - after_ms;
        std::array<double, 5> last = p_last_;
        const auto n = std::min<size_t>((size_t) p_n_, last.size());
        std::sort(last.begin(), last.begin() + n);
        p_ms_ = 0.5 * (last[(n - 1) / 2] + last[n / 2]);
        p_at_ = regime_round_;
    }
}

int WideCopy::cap(int neural, int lookup, int match) const {
    if (lookup <= neural) return neural;
    constexpr int kLong = SuffixDrafter::LONG_ORDER;
    const bool cooling = wide_cooldown_ > 0;
    if (cooling && match < 2 * kLong) return neural;
    const int held = std::clamp(wide_cap_, neural, lookup);
    return match >= kLong ? std::max(held, std::min(lookup, std::max(neural, 8))) : held;
}

int WideCopy::series_cap(int neural, int lookup, bool priced) const {
    if (priced) return cap(neural, lookup, 0);
    if (lookup <= neural || wide_cooldown_ > 0 || series_misses_ >= kSeriesMisses) return neural;
    return std::max(std::clamp(wide_cap_, neural, lookup), std::min(lookup, 2 * SuffixDrafter::LONG_ORDER));
}

void WideCopy::observe(int neural, int lookup, bool copied, int match, int t, int accepted) {
    if (lookup <= neural) return;
    const bool wide = t > neural;
    // two accepted drafts at least: a window of two rows accepts t - 2 = 0 of them by failing
    const bool clean = copied && accepted >= 2 && (accepted >= t - 2 || accepted >= 0.75 * (t - 1));
    if (clean && match == 0) series_misses_ = 0;
    // while cooling down only a wide copy (a long match let it through) or a long match ends the wait early
    if (clean && (wide_cooldown_ == 0 || wide || match >= 2 * SuffixDrafter::LONG_ORDER)) {
        const int reached = std::clamp(std::max(wide_cap_, t), neural, lookup);
        wide_cap_ = std::min(lookup, 2 * reached);
        wide_cooldown_ = 0;
        return;
    }
    if (copied && wide && (accepted < 3 || accepted < 0.35 * (t - 1))) {
        if (match == 0) ++series_misses_;
        wide_cap_ = std::max(neural, std::clamp(wide_cap_, neural, lookup) / 2);
        wide_cooldown_ = kCooldown;
        return;
    }
    if (!wide && wide_cooldown_ > 0) --wide_cooldown_;
}

double HeldCopy::cost_ms(int rows) const {
    if (n_ <= 0.0) return 0.0;
    const double mean_w = w_ / n_, mean_t = t_ / n_, var = ww_ / n_ - mean_w * mean_w;
    const double slope = var > 1.0 ? std::max(0.0, (wt_ / n_ - mean_w * mean_t) / var) : 0.0;
    return std::max(mean_t + slope * (rows - mean_w), 0.25 * mean_t);
}

int HeldCopy::width(int regular, int most, int widest) const {
    if (most <= regular || streak_ < std::max(2 * regular, wait_) || ms_ <= 0.0) return regular;
    if (n_ <= 0.0) return (4 * streak_) >> std::min(tried_, 8) >= widest ? std::min(most, streak_) : regular;
    const double s = streak_;
    double best = 1.03 * tok_ / ms_;
    int best_w = regular;
    for (const int w : {std::min(most, streak_ / 2), std::min(most, streak_), std::min<int>(most, 2 * streak_)}) {
        if (w <= regular) continue;
        const double hold = s / (s + w);
        const double rate = (hold * w + (1.0 - hold) * 0.5 * w) / (cost_ms(w) + (1.0 - hold) * cost_ms(w / 2));
        if (rate > best) best = rate, best_w = w;
    }
    return best_w;
}

void HeldCopy::observe(bool copied, int regular, int t, int accepted, double round_ms) {
    constexpr double kDecay = 0.9;
    if (accepted < t - 1 || (!copied && t < 2)) {
        if (copied && t > regular && n_ <= 0.0) ++tried_;
        // a text whose copies keep breaking: a wide window that broke off behind another doubles the copy the next waits for
        if (copied && t > regular && ++cut_ > 1) wait_ = std::min(2 * std::max(wait_, streak_), kMostWait);
        streak_ = 0;
        return;
    }
    if (!copied) return;
    streak_ += t;
    if (round_ms <= 0.0) return;
    if (t <= regular) {
        tok_ = kDecay * tok_ + t;
        ms_ = kDecay * ms_ + round_ms;
        return;
    }
    cut_ = wait_ = 0;
    n_ = kDecay * n_ + 1.0;
    w_ = kDecay * w_ + t;
    t_ = kDecay * t_ + round_ms;
    ww_ = kDecay * ww_ + static_cast<double>(t) * t;
    wt_ = kDecay * wt_ + t * round_ms;
}

}  // namespace basalt::spec
