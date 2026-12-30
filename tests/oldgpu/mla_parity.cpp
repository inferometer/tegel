// tests/oldgpu/mla_parity.cpp - the latent attention (src/oldgpu/mla.hpp). On the host: the E4M3 codes against a table
// built from the format's definition, the FP8 scale. Then on every visible card: the cache rows against the reference
// (FP16 and FP8 rows, text and picture positions, a ring), the rotation, the attention against the reference over a
// ring and over lists with sinks and, bit for bit, against the kernel it had before a few rows were spread over the card
// (mla_attend_before.hpp), a row's bits independent of the rows beside it, and on cards with FP16 tensor cores the same
// attention on them within the bound of its rounded weights and with the bits of its former kernels. Exit 77 without a card when the host part passed. `time`: the
// attention's time beside the former one's, on an idle card.
#include "mla_attend_before.hpp"
#include "oldgpu/mla.hpp"
#include "oldgpu/mla_few.hpp"
#include "oldgpu/mla_math.hpp"
#include "parity_card.hpp"

#include <tuple>

using namespace basalt::oldgpu;
using namespace parity;
namespace {

void host_part() {
    // every finite code decodes to the value its fields name, and encodes back to itself
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7f) == 0x7f) continue;
        const int e = (c >> 3) & 15, m = c & 7;
        const double v = (e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(static_cast<double>(m), -9)) * ((c & 0x80) ? -1.0 : 1.0);
        check(static_cast<double>(mla::e4m3_decode_host(static_cast<uint8_t>(c))) == v, "E4M3 code " + std::to_string(c) + " decodes");
        if ((c & 0x7f) != 0) check(mla::e4m3_encode_host(static_cast<float>(v)) == c, "E4M3 value of code " + std::to_string(c) + " encodes");
    }
    // nearest, ties to even, against a search over all codes
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> mag(-9.5f, 9.5f);
    int wrong = 0;
    for (int i = 0; i < 200000; ++i) {
        const float v = (i & 1 ? -1.0f : 1.0f) * std::exp2(mag(rng));
        const uint8_t got = mla::e4m3_encode_host(v);
        double best = INFINITY;
        int at = 0;
        for (int c = 0; c < 128; ++c) {
            if (c == 0x7f) continue;
            const double d = std::abs(static_cast<double>(mla::e4m3_decode_host(static_cast<uint8_t>(c))) - std::abs(static_cast<double>(v)));
            if (d < best || (d == best && (c & 1) == 0)) best = d, at = c;
        }
        wrong += (got & 0x7f) != at || ((got & 0x80) != 0) != (v < 0.0f);
    }
    check(wrong == 0, "E4M3 rounds to the nearest code, ties to even, saturating: " + std::to_string(wrong) + " of 200,000 differ");
    check(mla::fp8_scale(448.0f) == 1.0f && mla::fp8_scale(449.0f) == 2.0f && mla::fp8_scale(0.0f) == std::exp2(-13.0f) && mla::fp8_scale(100.0f) == 0.25f,
          "the FP8 row's scale is the least power of two not below max(largest / 448, 1e-4)");
    check(mla::bf16_value(mla::bf16_of(1.0f)) == 1.0f && mla::bf16_value(mla::bf16_of(1.00390625f)) == 1.0f && mla::bf16_value(mla::bf16_of(1.01171875f)) == 1.015625f, "BF16 rounds to nearest, ties to even");
}

struct Case {
    mla::Shape s;
    mla::Row row;
    int ring, rows, cap;
    bool pictures;
};

void run(const Case& c, unsigned seed) {
    const mla::Shape& s = c.s;
    const int W = s.rank + s.rot, Q = s.plain + s.rot;
    const std::string name = std::string(c.row == mla::Row::fp8 ? "fp8" : "fp16") + (c.ring ? " ring " : " ") + std::to_string(s.heads) + " heads, " + std::to_string(c.rows) +
                             " rows" + (c.pictures ? ", pictures" : "");
    std::mt19937 rng(seed);
    const size_t rb = mla::row_bytes(c.row, s.rank, s.rot);
    const int first_pos = c.ring ? 3 * c.ring + 5 : 0;   // a ring that has wrapped
    const int n_fill = c.ring ? c.ring : c.cap;           // positions written before the tested rows' cells are read
    // the cache: every position the rows may read, written by store() itself in pieces
    std::vector<float> kv = bell(static_cast<size_t>(n_fill) * W, 1.5f, rng), norm_w = bell(static_cast<size_t>(s.rank), 1.0f, rng);
    std::vector<int32_t> pos(static_cast<size_t>(n_fill)), pos3;
    for (int i = 0; i < n_fill; ++i) pos[static_cast<size_t>(i)] = first_pos + i;
    const int last = first_pos + n_fill;
    if (c.pictures) {
        pos3.resize(static_cast<size_t>(last) * 3);
        for (int p = 0; p < last; ++p) pos3[3 * p] = p / 2, pos3[3 * p + 1] = p % 37, pos3[3 * p + 2] = (p * 7) % 53;
    }
    Dev<int32_t> d_pos3(pos3);
    mla::Shape ds = s;
    if (c.pictures) ds.cell_pos = d_pos3.p;
    Dev<float> d_kv(kv), d_norm(norm_w);
    Dev<int32_t> d_pos(pos);
    const size_t cells = static_cast<size_t>(c.ring ? c.ring : c.cap);
    Dev<uint8_t> d_cache(cells * rb + 64);
    mla::Cache cache{d_cache.p, c.row, c.ring};
    for (int at = 0; at < n_fill; at += 100) mla::store(ds, d_kv.p + static_cast<size_t>(at) * W, W, d_norm.p, d_pos.p + at, std::min(100, n_fill - at), cache, nullptr);
    cu(cudaDeviceSynchronize(), "store");
    const std::vector<uint8_t> h_cache = d_cache.get();
    // rows against the reference
    double w_row = 0.0;
    int off_codes = 0, far_codes = 0;
    std::vector<double> ref(static_cast<size_t>(W));
    for (int i = 0; i < n_fill; ++i) {
        const int p = first_pos + i;
        const int32_t text[3] = {p, p, p};
        mla::row_reference(s, kv.data() + static_cast<size_t>(i) * W, norm_w.data(), c.pictures ? pos3.data() + 3 * static_cast<size_t>(p) : text, ref.data());
        const uint8_t* row = h_cache.data() + static_cast<size_t>(c.ring ? p % c.ring : p) * rb;
        for (int e = 0; e < W; ++e) {
            const double got = mla::row_value_host(row, c.row, s.rank, s.rot, e), want = ref[static_cast<size_t>(e)];
            if (c.row == mla::Row::fp8 && e < s.rank) {   // a code: the nearest one to the reference, or its neighbour where the reference sits at a tie
                float scale;
                std::memcpy(&scale, row + s.rank + (e / 128) * 4, 4);
                const uint8_t code = mla::e4m3_encode_host(mla::bf16_value(mla::bf16_of(static_cast<float>(want))) / scale);
                if (code != row[e]) ++off_codes, far_codes += std::abs(got - want) > 0.13 * std::abs(want) + 4e-3 * scale;
            } else {
                w_row = std::max(w_row, std::abs(got - want) / (std::abs(want) + 1e-3));
            }
        }
    }
    // FP16 rounds within 2^-11; BF16's rotated values within 2^-8; the angle's float sine adds a little at large positions
    check(w_row < (c.row == mla::Row::fp8 ? 5e-3 : 1.5e-3), name + ": cache rows against the reference, worst relative " + std::to_string(w_row));
    if (c.row == mla::Row::fp8)
        check(far_codes == 0 && off_codes <= n_fill * s.rank / 500, name + ": FP8 codes, " + std::to_string(off_codes) + " next to the reference's, " + std::to_string(far_codes) + " further");

    // queries: the rotation, then the attention
    const int R = c.rows;
    std::vector<float> q_in = bell(static_cast<size_t>(R) * s.heads * Q, 1.0f, rng), sinks = bell(static_cast<size_t>(s.heads), 1.0f, rng);
    std::vector<float> q_abs = bell(static_cast<size_t>(R) * s.heads * W, 0.6f, rng);   // the latent part; the rotated part is written over
    std::vector<int32_t> qpos(static_cast<size_t>(R)), first(static_cast<size_t>(R)), count(static_cast<size_t>(R)), list(static_cast<size_t>(R) * c.cap);
    std::uniform_int_distribution<int> any(0, 1 << 30);
    for (int r = 0; r < R; ++r) {
        const int p = last - R + r;   // the last rows written
        qpos[static_cast<size_t>(r)] = p;
        if (c.ring) {
            const int n = 1 + any(rng) % std::min(c.cap, c.ring - R);
            first[static_cast<size_t>(r)] = p + 1 - n, count[static_cast<size_t>(r)] = n;
        } else if (r % 3 == 0) {
            first[static_cast<size_t>(r)] = 0, count[static_cast<size_t>(r)] = std::min(c.cap, p + 1);
        } else {   // a list in rising order with gaps
            const int n = 1 + any(rng) % c.cap;
            first[static_cast<size_t>(r)] = -1, count[static_cast<size_t>(r)] = n;
            for (int j = 0; j < n; ++j) list[static_cast<size_t>(r) * c.cap + j] = static_cast<int32_t>(static_cast<int64_t>(j) * (p + 1) / n);
        }
    }
    Dev<float> d_qin(q_in), d_q(q_abs), d_sinks(sinks), d_out(static_cast<size_t>(R) * s.heads * s.rank);
    Dev<int32_t> d_qpos(qpos), d_first(first), d_count(count), d_list(list);
    mla::rotate(ds, d_qin.p + s.plain, Q, static_cast<int64_t>(s.heads) * Q, d_qpos.p, R, d_q.p + s.rank, W, static_cast<int64_t>(s.heads) * W, nullptr);
    cu(cudaDeviceSynchronize(), "rotate");
    const std::vector<float> q = d_q.get();
    double w_rot = 0.0;
    int lat_moved = 0;
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < s.heads; ++h) {
            const int p = qpos[static_cast<size_t>(r)];
            const int32_t text[3] = {p, p, p};
            const int32_t* p3 = c.pictures ? pos3.data() + 3 * static_cast<size_t>(p) : text;
            const float* in = q_in.data() + (static_cast<size_t>(r) * s.heads + h) * Q + s.plain;
            const float* got = q.data() + (static_cast<size_t>(r) * s.heads + h) * W + s.rank;
            for (int i = 0; i < s.rot / 2; ++i) {
                const int axis = i % 3 == 1 && i < 3 * s.sec_h ? 1 : i % 3 == 2 && i < 3 * s.sec_w ? 2 : 0;
                const double th = static_cast<double>(static_cast<float>(p3[axis]) * std::pow(s.base, -static_cast<float>(2 * i) / static_cast<float>(s.rot)));
                const double want[2] = {in[2 * i] * std::cos(th) - in[2 * i + 1] * std::sin(th), in[2 * i] * std::sin(th) + in[2 * i + 1] * std::cos(th)};
                w_rot = std::max(w_rot, worst(got + 2 * i, want, 2, 1e-2));
            }
            lat_moved += std::memcmp(got - s.rank, q_abs.data() + (static_cast<size_t>(r) * s.heads + h) * W, static_cast<size_t>(s.rank) * 4) != 0;
        }
    check(lat_moved == 0, name + ": the rotation left the latent part alone");
    check(w_rot < 2e-5, name + ": rotated query values, worst relative " + std::to_string(w_rot));

    mla::Cells cl{d_first.p, d_count.p, d_list.p, c.cap};
    Dev<float> work(mla::attend_work_bytes(s.heads, c.cap, R) / sizeof(float) + 1);
    const float mark = -7.0f;   // behind the scratch and the outputs: nothing may be written there
    cu(cudaMemcpy(work.p + work.n - 1, &mark, 4, cudaMemcpyHostToDevice), "upload");
    mla::attend(ds, cache, d_q.p, cl, d_sinks.p, R, c.cap, work.p, d_out.p, nullptr);
    cu(cudaDeviceSynchronize(), "attend");
    const std::vector<float> out = d_out.get();
    std::vector<double> want(out.size());
    mla::attend_reference(s, h_cache.data(), c.row, c.ring, q.data(), first.data(), count.data(), list.data(), c.cap, sinks.data(), R, want.data());
    const double w_att = worst(out.data(), want.data(), out.size(), 1e-2);
    check(w_att < 2e-4, name + ": attention against the reference, worst relative " + std::to_string(w_att));

    check(work.get().back() == mark, name + ": nothing written behind the scratch");
    mla::attend(ds, cache, d_q.p, cl, d_sinks.p, R, c.cap, work.p, d_out.p, nullptr);
    check(std::memcmp(d_out.get().data(), out.data(), out.size() * 4) == 0, name + ": a second call gives the same bits");
    before::attend(ds, cache, d_q.p, cl, d_sinks.p, R, c.cap, work.p, d_out.p, nullptr);
    cu(cudaDeviceSynchronize(), "the former attend");
    check(std::memcmp(d_out.get().data(), out.data(), out.size() * 4) == 0, name + ": the former kernel's bits");

    // every row alone: the same bits
    Dev<float> d_one(static_cast<size_t>(s.heads) * s.rank);
    int differ = 0;
    for (int r = 0; r < R; r += std::max(1, R / 5)) {
        const mla::Cells one{d_first.p + r, d_count.p + r, d_list.p + static_cast<size_t>(r) * c.cap, c.cap};
        mla::attend(ds, cache, d_q.p + static_cast<size_t>(r) * s.heads * W, one, d_sinks.p, 1, c.cap, work.p, d_one.p, nullptr);
        const std::vector<float> got = d_one.get();
        differ += std::memcmp(got.data(), out.data() + static_cast<size_t>(r) * s.heads * s.rank, got.size() * 4) != 0;
    }
    check(differ == 0, name + ": a row alone has the bits it has among others");

    // the tensor-core form: a bound against the reference, and a row's bits its own
    if (!mla::attend_cores_ok(cache)) return;
    Dev<float> work_c(mla::attend_work_bytes(s.heads, c.cap, R) / sizeof(float)), d_cores(static_cast<size_t>(R) * s.heads * s.rank);
    mla::attend_cores(ds, cache, d_q.p, cl, d_sinks.p, R, c.cap, work_c.p, d_cores.p, nullptr);
    cu(cudaDeviceSynchronize(), "attend_cores");
    const std::vector<float> got_c = d_cores.get();
    // The scores keep FP32's precision through the query's two halves. A weight rounds within 2^-11 of itself, so an output
    // moves by at most 2^-11 of the largest latent value among the cells; a tenth more for the scores' and the sums' own rounding.
    double v_max = 0.0, err_c = 0.0;
    for (size_t cell = 0; cell < cells; ++cell)
        for (int e = 0; e < s.rank; ++e) v_max = std::max(v_max, std::abs(static_cast<double>(mla::row_value_host(h_cache.data() + cell * rb, c.row, s.rank, s.rot, e))));
    for (size_t i = 0; i < got_c.size(); ++i) err_c = !(std::abs(got_c[i] - want[i]) <= 1e300) ? INFINITY : std::max(err_c, std::abs(got_c[i] - want[i]));
    check(err_c <= 1.1 * v_max / 2048.0, name + ": attention on tensor cores against the reference, worst error " + std::to_string(err_c) + " with a bound of " +
                                             std::to_string(1.1 * v_max / 2048.0));
    before::attend_cores(ds, cache, d_q.p, cl, d_sinks.p, R, c.cap, work_c.p, d_cores.p, nullptr);
    cu(cudaDeviceSynchronize(), "the former attend_cores");
    check(std::memcmp(d_cores.get().data(), got_c.data(), got_c.size() * 4) == 0, name + ": on tensor cores the former kernels' bits");
    int differ_c = 0;
    for (int r = 0; r < R; r += std::max(1, R / 5)) {
        const mla::Cells one{d_first.p + r, d_count.p + r, d_list.p + static_cast<size_t>(r) * c.cap, c.cap};
        mla::attend_cores(ds, cache, d_q.p + static_cast<size_t>(r) * s.heads * W, one, d_sinks.p, 1, c.cap, work_c.p, d_one.p, nullptr);
        const std::vector<float> got = d_one.get();
        differ_c += std::memcmp(got.data(), got_c.data() + static_cast<size_t>(r) * s.heads * s.rank, got.size() * 4) != 0;
    }
    check(differ_c == 0, name + ": on tensor cores a row alone has the bits it has among others");
}

mla::Shape sparse_layer() {   // Hy4's sparse layers: 32 heads over all positions
    mla::Shape s;
    s.heads = 32, s.plain = 192, s.rot = 64, s.rank = 512, s.base = 1e7f, s.scale = 0.0625f;
    return s;
}
mla::Shape window_layer() {   // its window layers: 64 heads over a ring
    mla::Shape s = sparse_layer();
    s.heads = 64, s.base = 1e4f;
    return s;
}

/// A prompt piece's attention on tensor cores: 128 rows, each with the cells of the row before it and one more, as its list or window has them.
void times_cores() {
    std::mt19937 rng(4);
    for (const auto& [s, ring, n, depth] : {std::tuple{window_layer(), 640, 512, 640}, std::tuple{sparse_layer(), 0, 2048, 8192}, std::tuple{sparse_layer(), 0, 2048, 65536}}) {
        const int W = s.rank + s.rot, rows = 128;
        Dev<float> kv(bell(static_cast<size_t>(8192) * W, 1.0f, rng)), norm(std::vector<float>(static_cast<size_t>(s.rank), 1.0f)), sinks(bell(static_cast<size_t>(s.heads), 1.0f, rng));
        std::vector<int32_t> p(8192), first(static_cast<size_t>(rows)), count(static_cast<size_t>(rows), n), list(static_cast<size_t>(rows) * n);
        Dev<uint8_t> cells(static_cast<size_t>(depth) * mla::row_bytes(mla::Row::fp16, s.rank, s.rot));
        const mla::Cache cache{cells.p, mla::Row::fp16, ring};
        if (!mla::attend_cores_ok(cache)) return;
        for (int at = 0; at < depth; at += 8192) {
            for (int i = 0; i < 8192; ++i) p[static_cast<size_t>(i)] = std::min(at + i, depth - 1);
            Dev<int32_t> d_p(p);
            mla::store(s, kv.p, W, norm.p, d_p.p, std::min(8192, depth - at), cache, nullptr);
            cu(cudaDeviceSynchronize(), "store");
        }
        for (int r = 0; r < rows; ++r) {
            first[static_cast<size_t>(r)] = ring > 0 ? r : -1;
            for (int j = 0; j < n; ++j) list[static_cast<size_t>(r) * n + j] = std::min(depth - 1, j / 4 * (depth / n) * 4 + r / 16 * 4 + j % 4);
        }
        Dev<int32_t> d_first(first), d_count(count), d_list(list);
        Dev<float> q(bell(static_cast<size_t>(rows) * s.heads * W, 0.6f, rng)), out(static_cast<size_t>(rows) * s.heads * s.rank), work(mla::attend_work_bytes(s.heads, n, rows) / sizeof(float));
        const mla::Cells cl{d_first.p, d_count.p, d_list.p, n};
        const double old = us_of([&] { before::attend_cores(s, cache, q.p, cl, sinks.p, rows, n, work.p, out.p, nullptr); });
        const double now = us_of([&] { mla::attend_cores(s, cache, q.p, cl, sinks.p, rows, n, work.p, out.p, nullptr); });
        std::printf("time tensor cores %2d heads, %4d of %5d cells, %d rows: former %8.1f us, now %8.1f us\n", s.heads, n, depth, rows, old, now);
    }
}

/// A written token's attention, and a window's: every cell attended lies in the list, four beside each other as groups do.
void times() {
    std::mt19937 rng(3);
    for (const mla::Row row : {mla::Row::fp16, mla::Row::fp8})
        for (const auto& [s, ring, n] : {std::tuple{window_layer(), 640, 512}, std::tuple{sparse_layer(), 0, 512}, std::tuple{sparse_layer(), 0, 2052}}) {
            if (ring > 0 && row == mla::Row::fp8) continue;   // the rings are FP16 always
            const int W = s.rank + s.rot, positions = ring > 0 ? ring : 8192, most = 16;
            Dev<float> kv(bell(static_cast<size_t>(positions) * W, 1.0f, rng)), norm(std::vector<float>(static_cast<size_t>(s.rank), 1.0f)), sinks(bell(static_cast<size_t>(s.heads), 1.0f, rng));
            std::vector<int32_t> p(static_cast<size_t>(positions)), first(most), count(most, n), list(static_cast<size_t>(most) * n);
            for (int i = 0; i < positions; ++i) p[static_cast<size_t>(i)] = i;
            for (int r = 0; r < most; ++r) {
                first[static_cast<size_t>(r)] = ring > 0 ? ring - n / 2 + r : -1;
                for (int j = 0; j < n; ++j) list[static_cast<size_t>(r) * n + j] = j / 4 * 4 * 3 + j % 4;
            }
            Dev<int32_t> d_p(p), d_first(first), d_count(count), d_list(list);
            Dev<uint8_t> rows_(static_cast<size_t>(positions) * mla::row_bytes(row, s.rank, s.rot));
            const mla::Cache cache{rows_.p, row, ring};
            mla::store(s, kv.p, W, norm.p, d_p.p, positions, cache, nullptr);
            Dev<float> q(bell(static_cast<size_t>(most) * s.heads * W, 0.6f, rng)), out(static_cast<size_t>(most) * s.heads * s.rank);
            Dev<float> work(mla::attend_work_bytes(s.heads, n, most) / sizeof(float));
            const mla::Cells cl{d_first.p, d_count.p, d_list.p, n};
            for (const int r : {1, 2, 4, 8, 16}) {
                const double old = us_of([&] { before::attend(s, cache, q.p, cl, sinks.p, r, n, work.p, out.p, nullptr); });
                const double now = us_of([&] { mla::attend(s, cache, q.p, cl, sinks.p, r, n, work.p, out.p, nullptr); });
                std::printf("time %s %2d heads, %4d cells, %2d rows: former %8.1f us, now %8.1f us\n", row == mla::Row::fp8 ? "fp8 " : "fp16", s.heads, n, r, old, now);
            }
        }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "time") return on_cards([] { times(); times_cores(); });
    host_part();
    check(mla::few_ok(sparse_layer(), 16, 2052) && mla::few_ok(window_layer(), 1, 512) && !mla::few_ok(sparse_layer(), 17, 512) && !mla::few_ok(sparse_layer(), 1, 8193),
          "up to 16 rows go the few rows' way");
    std::printf("host part: %s\n", failures ? "FAILED" : "passed");
    return on_cards([] {
        const mla::Shape sparse = sparse_layer(), window = window_layer();
        mla::Shape eight = sparse;
        eight.heads = 8;
        mla::Shape small = sparse;   // another geometry: 8 heads, a latent of 256
        small.heads = 8, small.rank = 256, small.rot = 32, small.plain = 64;
        mla::Shape pic = sparse;
        pic.sec_h = 10, pic.sec_w = 10;
        unsigned seed = 1;
        for (const mla::Row row : {mla::Row::fp16, mla::Row::fp8}) {
            run({sparse, row, 0, 9, 700, false}, seed++);
            run({sparse, row, 0, 70, 2052, false}, seed++);
            run({window, row, 576, 64, 512, false}, seed++);
            run({window, row, 576, 1, 512, false}, seed++);
            run({small, row, 0, 5, 300, false}, seed++);
            run({sparse, row, 0, 128, 129, false}, seed++);
            run({pic, row, 0, 6, 400, true}, seed++);
            for (const int rows : {1, 2, 8, 16, 17}) {   // both sides of the few rows' limit
                if (rows != 17) run({sparse, row, 0, rows, 2052, false}, seed++);   // 70 rows above
                run({window, row, 576, rows, 512, false}, seed++);
                run({eight, row, 0, rows, 515, false}, seed++);
            }
        }
    });
}
