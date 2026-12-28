// tests/oldgpu/expert_math_test.cpp - the newer functions of backend/common/expert_math.hpp against the C library, on the
// host: exp, tanh, GELU, log, softplus and the clamped SwiGLU, each within a stated error over the range a model uses.
#include "backend/common/expert_math.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace em = basalt::backend::expert_math;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

/// The largest error of f against g over [lo, hi] in `steps` steps, relative where |g| > 1, else absolute.
template <class F, class G>
double worst(F f, G g, double lo, double hi, int steps) {
    double w = 0.0;
    for (int i = 0; i <= steps; ++i) {
        const float x = static_cast<float>(lo + (hi - lo) * i / steps);
        const double want = g(static_cast<double>(x)), got = static_cast<double>(f(x));
        w = std::fmax(w, std::fabs(got - want) / std::fmax(1.0, std::fabs(want)));
    }
    return w;
}

}  // namespace

int main() {
    const double e = worst([](float x) { return em::exp_any(x); }, [](double x) { return std::exp(x); }, -30.0, 30.0, 600000);
    const double t = worst([](float x) { return em::tanh_any(x); }, [](double x) { return std::tanh(x); }, -25.0, 25.0, 500000);
    const double g = worst([](float x) { return em::gelu_tanh(x); },
                           [](double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }, -40.0, 40.0, 800000);
    const double l = worst([](float x) { return em::log_normal(x); }, [](double x) { return std::log(x); }, 1e-6, 1e6, 1000000);
    const double l1 = worst([](float x) { return em::log_normal(x); }, [](double x) { return std::log(x); }, 0.5, 4.0, 1000000);
    const double s = worst([](float x) { return em::softplus(x); }, [](double x) { return std::log1p(std::exp(x)); }, -40.0, 40.0, 800000);
    std::printf("  worst errors: exp %.3g  tanh %.3g  gelu %.3g  log %.3g (near 1: %.3g)  softplus %.3g\n", e, t, g, l, l1, s);
    expect(e < 4e-7, "exp_any within 4e-7 relative on [-30, 30]");
    expect(t < 3e-7, "tanh_any within 3e-7 on [-25, 25]");
    expect(g < 6e-7, "gelu_tanh within 6e-7 on [-40, 40]");
    expect(l < 4e-7 && l1 < 2e-7, "log_normal within 4e-7 on [1e-6, 1e6]");
    expect(s < 4e-7, "softplus within 4e-7 on [-40, 40]");
    expect(em::gelu_tanh(0.0f) == 0.0f && em::tanh_any(0.0f) == 0.0f && em::log_normal(1.0f) == 0.0f, "exact at 0 and 1");
    expect(em::swiglu_clamped(12.0f, 30.0f, 10.0f, 10.0f) == em::silu(10.0f) * 10.0f && em::swiglu_clamped(12.0f, -30.0f, 10.0f, 10.0f) == em::silu(10.0f) * -10.0f,
           "the clamped SwiGLU stops gate and up at their limits");
    expect(em::swiglu_clamped(1.5f, -2.5f, 0.0f, 0.0f) == em::silu(1.5f) * -2.5f && em::swiglu_clamped(1.5f, -2.5f, 10.0f, 10.0f) == em::silu(1.5f) * -2.5f,
           "and is SiLU times up inside them or without limits");
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
