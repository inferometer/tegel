// src/oldgpu/stubs/gdn_window_stub.cu - old-GPU profile replacement for src/kernels/cuda/gdn_window.cu.
//
// The decode GDN recurrence is a four-block cluster kernel (sm_90+) with an sm_80 cp.async split path; the cluster
// form is rejected by ptxas on Pascal through Ampere and the split path is not yet wired for these profiles (T5/T6/T7).
// dec_gdn_rec_supported() reports false so model load and callers refuse through the normal capability check; any
// direct call still fails loudly.
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

[[noreturn]] void unavailable(const char* what) {
    basalt::log::error("basalt", "dec GDN window %s is unavailable in an old-GPU build (cluster recurrence not ported yet)",
                       what);
    std::exit(1);
}

}  // namespace

bool dec_gdn_rec_supported(int) { return false; }
void dec_gdn_rec(const DecRecArgs&, int, void*) { unavailable("dec_gdn_rec"); }
void dec_gdn_rec_seg(const DecRecArgs&, const SegRow*, size_t, int, int, void*, const SegDst*, size_t, size_t) {
    unavailable("dec_gdn_rec_seg");
}
void dec_gdn_rec_seg_split(const DecRecArgs&, const SegRow*, size_t, int, int, int, void*, const SegDst*, size_t, size_t,
                           const float*) {
    unavailable("dec_gdn_rec_seg_split");
}
void dec_gdn_gates(const DecRecArgs&, int, float*, void*) { unavailable("dec_gdn_gates"); }
void dec_gdn_rec_split(const DecRecArgs&, int, void*) { unavailable("dec_gdn_rec_split"); }
void dec_gdn_rec_norm(const DecRecArgs&, int, void*) { unavailable("dec_gdn_rec_norm"); }
// gdn_conv_commit / gdn_commit_layers live in gdn_commit.cu, which builds cleanly on all profile arches.

}  // namespace basalt::kernels
