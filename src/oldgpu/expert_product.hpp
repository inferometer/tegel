// src/oldgpu/expert_product.hpp - what the expert tier asks of a model: how each layer's experts lie, and their product on
// a card and on the CPU. The tier decides where an expert runs; formats, activation and its cap are the product's.
#pragma once

#include "basalt/core/expert_form.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::oldgpu {

/// One layer's experts: an expert is its gate rows (a gated model's), its up rows, then its down rows.
struct ExpertLayer {
    int up_type = -1;              ///< of the gate rows too, unless gate_type says otherwise
    int down_type = -1;
    uint64_t file_at = 0;          ///< the layer's first expert in the experts section
    size_t bytes = 0;              ///< an expert's, and from one to the next in the file
    size_t up_at = 0, down_at = 0; ///< in an expert; the gate rows, if any, come first
    size_t tail = 0;               ///< zeros a card keeps after an expert, for products that read on past its last row
    int gate_type = -1;            ///< a gated model's, -1: up_type
    int gate() const { return gate_type < 0 ? up_type : gate_type; }
    bool mixed() const { return gate() != up_type; }
};

struct ExpertShape {
    int n_in = 0, n_ff = 0;        ///< widths: up is [n_ff][n_in], down [n_in][n_ff]
    int n_expert = 0, n_used = 0;  ///< of a layer; of a row
    bool gated = false;
    std::vector<ExpertLayer> layers;   ///< the tier's, any mix of types and sizes
    /// The most bytes an expert has, with its tail or without.
    size_t largest(bool with_tail) const;
};

/// One card's products. Every launch is one layer's, a pure enqueue on the stream. Pair p is row p / n_used's.
class ExpertProduct {
public:
    struct Work {
        const uint8_t* blob = nullptr;                ///< on the card
        const std::vector<int32_t>* pairs = nullptr;
    };
    struct Launch {
        int layer = 0;
        const std::vector<Work>* work = nullptr;      ///< at most open()'s `most` pairs
        const float* x = nullptr;                     ///< [rows][n_in]
        int rows = 0;                                 ///< rounded(): x's rows, where they are in enough of the layer's pairs to be rounded once; 0: a pair at a time
        float* out = nullptr;                         ///< [n_in] a pair, unweighted: pair p in row p,
        bool packed = false;                          ///< or the i-th pair of the work in row i
        bool ram_form = false;                        ///< the experts lie as ExpertModel::ram_form() says (exact and beside)
    };
    virtual ~ExpertProduct() = default;
    /// A new layer: the work launched before has run, so host tables may be written again.
    virtual void begin() = 0;
    /// The CPU's bits, whatever else shares the launch.
    virtual bool exact(cudaStream_t s, const Launch& l, std::string& err) = 0;
    /// A long chunk's, faster and with other rounding; only where ExpertModel::rounds().
    virtual bool rounded(cudaStream_t s, const Launch& l, std::string& err) = 0;

    /// rounded() for experts that lie in host memory, as the file has them or in RAM's form: the CPU computes their products with the
    /// card's integers while the card and its link do other work, and the card only rounds. The same bits as rounded().
    /// The pairs of a layer it takes at most; 0: none, as for a type the CPU has no such product for.
    virtual int beside_pairs(int /*layer*/) const { return 0; }
    /// Starts on the rows as they are behind the work `s` holds now. l.work's experts in host memory, l.out on the card.
    virtual bool beside_begin(cudaStream_t /*s*/, const Launch& /*l*/, std::string& /*err*/) { return false; }
    /// Computes them; `s` then waits for their way into l.out. Adds the CPU's time and the waits for the card's steps.
    virtual bool beside_end(cudaStream_t /*s*/, double& /*cpu_us*/, double& /*steps_us*/, std::string& /*err*/) { return false; }
};

class ExpertModel {
public:
    virtual ~ExpertModel() = default;
    const ExpertShape& shape() const { return shape_; }

    /// Whether the current card runs ExpertProduct::rounded for every type the layers have, reading no further past an
    /// expert than its layer's tail.
    virtual bool rounds() const = 0;
    /// Device bytes make() takes.
    virtual uint64_t bytes(int most, int total, bool rounded) const = 0;
    /// How the RAM tier holds a layer's experts, null for as in the file. The model keeps it.
    virtual const core::ExpertForm* ram_form(int /*layer*/) const { return nullptr; }
    /// Whether ExpertProduct::exact is faster with the experts in that form.
    virtual bool ram_form_on_card() const { return false; }
    /// The current card's products, every kernel they need loaded. `most`: the pairs of a launch. `total`: the pairs
    /// between two begin() calls, over at most n_expert experts. `at`: bytes() of device memory for its buffers, which others
    /// may write whenever none of its work is queued; null: memory of its own.
    virtual std::unique_ptr<ExpertProduct> make(int most, int total, bool rounded, uint8_t* at, std::string& err) const = 0;

    struct Host {
        int layer = 0;
        const uint8_t* const* blobs = nullptr;        ///< [n_expert], where the layer's experts lie in host memory
        const int32_t* ids = nullptr;                 ///< [rows][n_used], -1: not in this call
        const float* x = nullptr;                     ///< [rows][n_in]
        float* out = nullptr;                         ///< [rows * n_used][n_in], unweighted, only the named pairs'
        int rows = 0;
        bool ram_form = false;                        ///< they lie as ram_form() says
    };
    virtual bool on_cpu(const Host& h, std::string& err) const = 0;

protected:
    ExpertShape shape_;
};

}  // namespace basalt::oldgpu
