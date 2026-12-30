// tests/oldgpu/pooled_index_parity.cpp - the pooled sparse indexer (src/oldgpu/pooled_index.hpp). On the host: the
// selection's reference on rows with equal scores. Then on every visible card: raw rows, pooled keys (text and picture
// positions, a ring that has wrapped), scores against the references, and the selection exactly, with ties, with rows
// that do not select, and with scores of 40,000 groups; the scores have the bits of the kernel before (pooled_index_before.cu)
// for 1 to 128 rows. Exit 77 without a card when the host part passed. `time`: the scores beside the former kernel's.
#include "oldgpu/pooled_index.hpp"
#include "parity_card.hpp"

#include <utility>

namespace before {
void scores(const basalt::oldgpu::index::Shape& s, const float* q, const float* w, float w_scale, const uint16_t* pooled, const int32_t* meta, int rows, int keep, float* out,
            int64_t stride);
}

using namespace basalt::oldgpu;
using namespace parity;
namespace {

void host_part() {
    const float s[10] = {1.0f, 3.0f, 3.0f, 0.5f, 3.0f, 2.0f, 2.0f, -1.0f, 2.0f, 0.0f};
    int32_t cells[2 * 4 + 3];
    index::select_reference(s, 10, 4, 2, 20, 3, cells);
    const int32_t want[11] = {2, 3, 4, 5, 8, 9, 10, 11, 20, 21, 22};   // groups 1, 2, 4 (the 3s) and 5 (the first 2)
    check(std::memcmp(cells, want, sizeof want) == 0, "the reference takes the lower group among equal scores, in group order, then the tail");
    // a row's cells: never more than most_cells(), which some row reaches, with the row's own group among top_k (Hy4's
    // files: keep = top_k / pool - 1) and beside it (keep = top_k / pool); a row's list holds what select() writes
    for (const auto& [keep, pool] : {std::pair<int, int>{511, 4}, {512, 4}, {3, 4}, {4, 4}, {7, 1}, {2, 8}}) {
        const int most = index::most_cells(keep, pool);
        int over = 0, top = 0, wrong = 0;
        for (int64_t p = 0; p < int64_t{6} * most; ++p) {
            const index::RowCells c = index::row_cells(p, keep, pool);
            over += c.count > most, top = std::max(top, c.count);
            wrong += c.groups != p / pool || c.tail0 != c.groups * pool || c.tail_n < 1 || c.tail_n > pool || c.tail0 + c.tail_n - 1 != p;
            wrong += c.selects != (p / pool > keep) || c.count != (c.selects ? keep * pool + c.tail_n : p + 1);
        }
        check(over == 0 && top == most && wrong == 0, "keep " + std::to_string(keep) + " groups of " + std::to_string(pool) + ": a row attends at most " +
                                                          std::to_string(most) + " cells, and one attends as many");
    }
    check(index::most_cells(2048 / 4 - 1, 4) == 2048 && index::most_cells(2048 / 4, 4) == 2052, "the most cells of Hy4's indexer with and without its tail among top_k");
}

void keys_and_scores(const index::Shape& s, int rows, int ring, bool pictures, unsigned seed) {
    const std::string name = std::to_string(s.heads) + " heads of " + std::to_string(s.dim) + ", groups of " + std::to_string(s.pool) + ", " + std::to_string(rows) +
                             " rows" + (pictures ? ", pictures" : "");
    std::mt19937 rng(seed);
    const int D = s.dim, first_pos = 2 * ring + s.pool * 3;   // rows first_pos .. first_pos + rows - 1, whole groups
    const std::vector<float> k = bell(static_cast<size_t>(rows) * D, 2.0f, rng), k_norm = bell(static_cast<size_t>(D), 1.0f, rng),
                             wv = bell(static_cast<size_t>(D) * D, 0.1f, rng), wg = bell(static_cast<size_t>(D) * D, 0.1f, rng),
                             ape = bell(static_cast<size_t>(s.pool) * D, 0.5f, rng), norm_w = bell(static_cast<size_t>(D), 1.0f, rng);
    std::vector<int32_t> pos(static_cast<size_t>(rows)), pos3;
    for (int r = 0; r < rows; ++r) pos[static_cast<size_t>(r)] = first_pos + r;
    const int last = first_pos + rows;
    if (pictures) {
        pos3.resize(static_cast<size_t>(last) * 3);
        for (int p = 0; p < last; ++p) pos3[3 * p] = p / 3, pos3[3 * p + 1] = p % 29, pos3[3 * p + 2] = (p * 5) % 31;
    }
    Dev<int32_t> d_pos(pos), d_pos3(pos3);
    index::Shape ds = s;
    if (pictures) ds.cell_pos = d_pos3.p;
    Dev<float> d_k(k), d_kn(k_norm), d_wv(wv), d_wg(wg), d_ape(ape), d_nw(norm_w), d_val(static_cast<size_t>(ring) * D), d_gate(static_cast<size_t>(ring) * D);
    const int groups = rows / s.pool, g0 = first_pos / s.pool;
    Dev<uint16_t> d_pool(static_cast<size_t>(g0 + groups) * D);
    std::vector<double> rv(static_cast<size_t>(rows) * D), rg(rv.size());
    index::raw_rows_reference(s, k.data(), k_norm.data(), wv.data(), wg.data(), rows, rv.data(), rg.data());
    // as a stage feeds them: a piece of whole groups that the ring holds, its keys pooled before the next piece writes over it
    const int piece = std::min(rows, (ring / 2) / s.pool * s.pool);
    double w_raw = 0.0, w_key = 0.0;
    std::vector<double> key(static_cast<size_t>(D));
    std::vector<float> key_f(static_cast<size_t>(D));
    for (int r0 = 0; r0 < rows; r0 += piece) {
        const int n = std::min(piece, rows - r0), n_groups = n / s.pool;
        index::raw_rows(ds, d_k.p + static_cast<size_t>(r0) * D, d_kn.p, d_wv.p, d_wg.p, d_pos.p + r0, n, ring, d_val.p, d_gate.p, nullptr);
        index::pool(ds, d_val.p, d_gate.p, d_ape.p, d_nw.p, ring, first_pos + r0, n_groups, d_pool.p, nullptr);
        cu(cudaDeviceSynchronize(), "raw rows and pooled keys");
        const std::vector<float> val = d_val.get(), gate = d_gate.get();
        const std::vector<uint16_t> keys = d_pool.get();
        for (int r = r0; r < r0 + n; ++r) {
            const size_t cell = static_cast<size_t>((first_pos + r) % ring) * D, at = static_cast<size_t>(r) * D;
            w_raw = std::max({w_raw, worst(val.data() + cell, rv.data() + at, static_cast<size_t>(D), size_of(rv.data() + at, static_cast<size_t>(D))),
                              worst(gate.data() + cell, rg.data() + at, static_cast<size_t>(D), size_of(rg.data() + at, static_cast<size_t>(D)))});
        }
        for (int g = r0 / s.pool; g < r0 / s.pool + n_groups; ++g) {
            const int gp = first_pos + g * s.pool;
            const size_t cell = static_cast<size_t>(gp % ring) * D;
            const int32_t text[3] = {gp, gp, gp};
            index::pool_reference(s, val.data() + cell, gate.data() + cell, ape.data(), norm_w.data(), pictures ? pos3.data() + 3 * static_cast<size_t>(gp) : text, key.data());
            for (int d = 0; d < D; ++d) key_f[static_cast<size_t>(d)] = index::half_value_host(keys[static_cast<size_t>(g0 + g) * D + d]);
            w_key = std::max(w_key, worst(key_f.data(), key.data(), static_cast<size_t>(D), size_of(key.data(), static_cast<size_t>(D))));
        }
    }
    check(w_raw < 2e-5, name + ": value and gate rows against the reference, worst error over a row's size " + std::to_string(w_raw * 1e6) + "e-6");
    check(w_key < 1e-3, name + ": pooled keys against the reference (FP16), worst error over a key's size " + std::to_string(w_key * 1e6) + "e-6");
    const std::vector<uint16_t> pooled = d_pool.get();

    // scores of rows with different numbers of groups, over the keys just made (from group g0 on: the earlier ones are zero)
    const int R = 11, keep = 3, n_keys = g0 + groups;
    const std::vector<float> q = bell(static_cast<size_t>(R) * s.heads * D, 1.0f, rng), w = bell(static_cast<size_t>(R) * s.heads, 1.0f, rng);
    std::vector<int32_t> meta(static_cast<size_t>(R) * 3);
    for (int r = 0; r < R; ++r) meta[3 * static_cast<size_t>(r)] = r % 4 == 1 ? keep : std::max(keep + 1, n_keys - 2 * r), meta[3 * r + 1] = n_keys * s.pool, meta[3 * r + 2] = 1 + r % s.pool;
    const int64_t stride = n_keys + 4;
    Dev<float> d_q(q), d_w(w), d_sc(static_cast<size_t>(R) * stride);
    Dev<int32_t> d_meta(meta);
    index::scores(ds, d_q.p, d_w.p, 0.25f, d_pool.p, d_meta.p, R, keep, d_sc.p, stride, nullptr);
    cu(cudaDeviceSynchronize(), "scores");
    const std::vector<float> sc = d_sc.get();
    double w_sc = 0.0;
    int beyond = 0;
    std::vector<double> want(static_cast<size_t>(stride));
    for (int r = 0; r < R; ++r) {
        const int scored = meta[3 * static_cast<size_t>(r)] <= keep ? 0 : meta[3 * static_cast<size_t>(r)];
        for (int g = 0; g < scored; ++g)
            want[static_cast<size_t>(g)] = index::score_reference(s, q.data() + static_cast<size_t>(r) * s.heads * D, w.data() + static_cast<size_t>(r) * s.heads, 0.25f, pooled.data() + static_cast<size_t>(g) * D);
        // a score is a signed sum over the heads: its error is measured by the row's scores, not by one that happens to be small
        w_sc = std::max(w_sc, worst(sc.data() + static_cast<size_t>(r) * stride, want.data(), static_cast<size_t>(scored), size_of(want.data(), static_cast<size_t>(scored))));
        for (int g = scored; g < stride; ++g) beyond += sc[static_cast<size_t>(r) * stride + g] != 0.0f;
    }
    check(w_sc < 2e-5, name + ": scores against the reference, worst error over a row's size " + std::to_string(w_sc * 1e6) + "e-6");
    check(beyond == 0, name + ": no score written past a row's groups or for a row that does not select");
}

void selection(int groups, int keep, int pool, int rows, int levels, unsigned seed) {
    const std::string name = "selection of " + std::to_string(keep) + " of " + std::to_string(groups) + " groups, " + std::to_string(levels) + " score levels";
    std::mt19937 rng(seed);
    const int64_t stride = groups + 8;
    const int cs = keep * pool + pool;
    std::vector<float> sc(static_cast<size_t>(rows) * stride);
    std::uniform_int_distribution<int> level(-levels / 2, levels / 2);
    for (float& v : sc) v = levels > 0 ? 0.125f * static_cast<float>(level(rng)) : std::normal_distribution<float>(0.0f, 3.0f)(rng);
    std::vector<int32_t> meta(static_cast<size_t>(rows) * 3);
    for (int r = 0; r < rows; ++r) {
        const int n = r == 1 ? keep : r == 2 ? keep + 1 : groups - (r * 37) % std::max(1, groups - keep - 1);
        meta[3 * static_cast<size_t>(r)] = n, meta[3 * r + 1] = n * pool, meta[3 * r + 2] = 1 + r % pool;
    }
    Dev<float> d_sc(sc);
    Dev<int32_t> d_meta(meta), d_cells(static_cast<size_t>(rows) * cs);
    index::select(d_sc.p, stride, d_meta.p, rows, keep, pool, d_cells.p, cs, nullptr);
    cu(cudaDeviceSynchronize(), "select");
    const std::vector<int32_t> cells = d_cells.get();
    int wrong = 0, written = 0;
    std::vector<int32_t> want(static_cast<size_t>(cs));
    for (int r = 0; r < rows; ++r) {
        const int n = meta[3 * static_cast<size_t>(r)], tail = meta[3 * r + 2];
        const int32_t* got = cells.data() + static_cast<size_t>(r) * cs;
        if (n <= keep) {
            for (int i = 0; i < cs; ++i) written += got[i] != 0;
            continue;
        }
        index::select_reference(sc.data() + static_cast<size_t>(r) * stride, n, keep, pool, n * pool, tail, want.data());
        wrong += std::memcmp(got, want.data(), static_cast<size_t>(keep * pool + tail) * 4) != 0;
    }
    check(wrong == 0, name + ": " + std::to_string(wrong) + " of " + std::to_string(rows) + " rows differ from the reference");
    check(written == 0, name + ": a row that does not select is left alone");
}

struct Scored {
    index::Shape s;
    int groups, rows, keep = 511;
    int64_t stride;
    Dev<float> q, w, out;
    Dev<uint16_t> keys;
    Dev<int32_t> meta;
    Scored(const index::Shape& shape, int n_groups, int n_rows, std::mt19937& rng)
        : s(shape), groups(n_groups), rows(n_rows), stride((n_groups + 3) / 4 * 4), q(bell(static_cast<size_t>(n_rows) * s.heads * s.dim, 1.0f, rng)),
          w(bell(static_cast<size_t>(n_rows) * s.heads, 1.0f, rng)), out(static_cast<size_t>(n_rows) * stride), keys(halves(static_cast<size_t>(n_groups) * s.dim, rng)),
          meta(metas()) {}
    static std::vector<uint16_t> halves(size_t n, std::mt19937& rng) {   // FP16 values between 2^-6 and 4, both signs
        std::vector<uint16_t> v(n);
        for (uint16_t& x : v) x = static_cast<uint16_t>(((rng() & 1u) << 15) | ((9u + rng() % 8u) << 10) | (rng() & 1023u));
        return v;
    }
    std::vector<int32_t> metas() const {
        std::vector<int32_t> m(static_cast<size_t>(rows) * 3);
        for (int r = 0; r < rows; ++r) m[3 * static_cast<size_t>(r)] = r % 7 == 3 && rows > 1 ? keep : groups - (rows - 1 - r) / 4, m[3 * r + 1] = groups * s.pool, m[3 * r + 2] = 1;
        return m;
    }
    void now() { index::scores(s, q.p, w.p, 1.0f, keys.p, meta.p, rows, keep, out.p, stride, nullptr); }
    void former() { before::scores(s, q.p, w.p, 1.0f, keys.p, meta.p, rows, keep, out.p, stride); }
};
void former_bits(const index::Shape& s, int groups, int rows, unsigned seed) {
    std::mt19937 rng(seed);
    Scored c(s, groups, rows, rng);
    const std::vector<float> mark(c.out.n, -7.0f);
    c.out.put(mark), c.now();
    cu(cudaDeviceSynchronize(), "scores");
    const std::vector<float> got = c.out.get();
    c.out.put(mark), c.former();
    cu(cudaDeviceSynchronize(), "the former scores");
    check(std::memcmp(got.data(), c.out.get().data(), got.size() * 4) == 0,
          std::to_string(s.heads) + " heads of " + std::to_string(s.dim) + ", " + std::to_string(rows) + " rows over " + std::to_string(groups) + " groups: the former kernel's scores");
}
index::Shape hy4_indexer() {   // Hy4-flash: 16 heads of 128, groups of 4, 64 rotated values
    index::Shape s;
    s.heads = 16, s.dim = 128, s.rot = 64, s.pool = 4;
    return s;
}
void times() {
    std::mt19937 rng(6);
    Dev<int32_t> cells(2048);
    for (const int groups : {2048, 8192, 32768})
        for (const int rows : {1, 4, 128}) {
            Scored c(hy4_indexer(), groups, rows, rng);
            const double old = us_of([&] { c.former(); }), now = us_of([&] { c.now(); });
            const double pick = us_of([&] { index::select(c.out.p, c.stride, c.meta.p, 1, c.keep, c.s.pool, cells.p, 2048, nullptr); });
            std::printf("time scores %3d rows over %5d groups: former %8.1f us, now %8.1f us; one row's selection %8.1f us\n", rows, groups, old, now, pick);
        }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "time") return on_cards(times);
    host_part();
    std::printf("host part: %s\n", failures ? "FAILED" : "passed");
    return on_cards([] {
        const index::Shape hy4 = hy4_indexer();
        index::Shape plain = hy4;   // an unpooled indexer
        plain.pool = 1, plain.heads = 4, plain.dim = 64, plain.rot = 0;
        index::Shape pic = hy4;
        pic.sec_h = 10, pic.sec_w = 10;
        keys_and_scores(hy4, 4 * 300, 2048, false, 1);
        keys_and_scores(hy4, 4 * 700, 2048, false, 2);   // the ring wraps under the rows
        keys_and_scores(plain, 500, 512, false, 3);
        keys_and_scores(pic, 4 * 90, 512, true, 4);
        for (const int rows : {1, 2, 8, 9, 128}) former_bits(hy4, 1300, rows, 20u + static_cast<unsigned>(rows));
        former_bits(hy4, 9001, 1, 11), former_bits(hy4, 9001, 11, 12), former_bits(plain, 1300, 9, 13), former_bits(plain, 515, 1, 14);
        selection(2000, 511, 4, 9, 0, 5);
        selection(2000, 511, 4, 9, 7, 6);       // many equal scores
        selection(40000, 511, 4, 5, 0, 7);
        selection(40000, 511, 4, 5, 3, 8);
        selection(600, 511, 4, 6, 1, 9);        // all equal: the first 511 groups
        selection(1030, 64, 1, 12, 5, 10);
    });
}
