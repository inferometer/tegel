// tests/backend/arch/mamba_test_common.hpp - shared Python-derived Mamba-2 oracle fixture and host scalar reference
// used by the four old-GPU arch host tests. No CUDA and no inclusion of backend headers (the test passes the
// backend's own scalar helpers into reference_forward).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::backend::arch::mamba_test {

inline constexpr int kRows = 3;
inline constexpr int kEmbd = 4;
inline constexpr int kHeads = 2;
inline constexpr int kHeadDim = 2;
inline constexpr int kInner = 4;
inline constexpr int kGroups = 2;
inline constexpr int kState = 4;
inline constexpr int kConvWidth = 4;
inline constexpr int kConvDim = 20;
inline constexpr int kInProj = 26;
inline constexpr float kEps = 1e-5f;

inline constexpr float kFixtureX[12] = {1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, -0.5f};
inline constexpr float kFixtureInProj[104] = {0.56f, -0.07f, -0.59f, 0.49f, 0.53f, 0.1f, 0.21f, -0.5f, 0.32f, -0.32f, -0.56f, 0.35f, -0.18f, 0.15f, 0.14f, -0.42f, -0.38f, -0.46f, -0.58f, -0.02f, 0.56f, -0.52f, 0.05f, -0.04f, 0.12f, -0.49f, 0.09f, -0.28f, 0.07f, 0.17f, -0.02f, -0.17f, -0.3f, 0.52f, -0.06f, 0.04f, -0.58f, 0.01f, -0.59f, -0.43f, -0.03f, -0.15f, -0.53f, 0.11f, -0.4f, 0.07f, -0.43f, 0.52f, 0.33f, 0.55f, -0.43f, -0.23f, -0.55f, -0.27f, 0.37f, -0.39f, -0.41f, 0.55f, -0.41f, 0.4f, -0.55f, -0.14f, -0.18f, -0.19f, 0.38f, -0.03f, 0.34f, -0.03f, 0.38f, 0.46f, -0.07f, 0.34f, 0.38f, -0.25f, -0.45f, -0.38f, -0.08f, -0.46f, 0.04f, 0.4f, -0.02f, 0.38f, 0.19f, 0.17f, -0.19f, 0.24f, 0.37f, -0.41f, 0.49f, -0.28f, -0.41f, 0.41f, 0.26f, 0.35f, -0.06f, -0.52f, -10.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
inline constexpr float kFixtureConvW[80] = {-0.18f, 0.45f, -0.43f, -0.24f, -0.43f, -0.07f, -0.3f, -0.1f, 0.2f, 0.39f, 0.0f, 0.32f, -0.14f, 0.36f, 0.02f, 0.2f, -0.33f, 0.08f, -0.2f, 0.31f, 0.03f, -0.0f, 0.27f, 0.05f, -0.17f, -0.37f, 0.12f, 0.43f, 0.34f, -0.43f, -0.17f, -0.5f, 0.17f, 0.14f, 0.26f, -0.35f, -0.28f, -0.07f, 0.24f, -0.29f, 0.32f, -0.12f, 0.37f, 0.46f, 0.04f, 0.42f, -0.08f, 0.19f, 0.35f, 0.34f, -0.41f, -0.24f, -0.09f, 0.36f, -0.22f, -0.39f, -0.12f, -0.29f, 0.22f, 0.09f, -0.45f, 0.38f, -0.06f, 0.28f, -0.33f, -0.19f, -0.43f, -0.11f, -0.07f, 0.18f, -0.02f, -0.1f, -0.02f, -0.22f, -0.13f, 0.1f, -0.29f, 0.02f, 0.43f, -0.04f};
inline constexpr float kFixtureConvBias[20] = {0.07f, 0.06f, 0.12f, 0.09f, 0.06f, -0.16f, -0.05f, 0.12f, -0.17f, -0.14f, 0.16f, 0.04f, 0.19f, 0.1f, 0.2f, -0.08f, 0.07f, -0.07f, 0.18f, -0.08f};
inline constexpr float kFixtureDtBias[2] = {0.0f, 0.1f};
inline constexpr float kFixtureSsmA[2] = {-1.0f, -2.0f};
inline constexpr float kFixtureSsmD[2] = {0.5f, -0.25f};
inline constexpr float kFixtureSsmNorm[4] = {1.0f, 2.0f, 0.5f, 1.5f};
inline constexpr float kFixtureHist0[60] = {-0.06f, 0.06f, -0.04f, 0.01f, 0.02f, -0.03f, -0.03f, -0.04f, -0.05f, 0.05f, 0.02f, 0.01f, 0.06f, -0.05f, -0.07f, -0.09f, -0.09f, 0.1f, 0.09f, 0.03f, 0.1f, 0.0f, -0.01f, 0.0f, -0.09f, 0.05f, -0.04f, 0.04f, 0.08f, -0.06f, 0.0f, 0.03f, 0.06f, 0.04f, -0.03f, 0.01f, -0.07f, -0.0f, 0.09f, 0.09f, -0.07f, 0.01f, 0.02f, -0.07f, 0.09f, -0.05f, -0.07f, 0.0f, 0.0f, 0.05f, 0.07f, -0.03f, 0.04f, 0.01f, 0.01f, 0.02f, -0.01f, -0.03f, 0.09f, 0.05f};
inline constexpr float kFixtureState0[16] = {0.07f, 0.15f, 0.04f, -0.17f, -0.11f, 0.12f, -0.06f, 0.18f, 0.08f, -0.05f, -0.0f, -0.18f, -0.02f, -0.17f, -0.08f, 0.17f};
inline constexpr float kFixtureOutW[16] = {-0.13f, -0.42f, -0.45f, -0.35f, 0.36f, -0.35f, -0.16f, 0.26f, 0.05f, 0.61f, -0.02f, -0.11f, 0.16f, -0.4f, 0.56f, -0.18f};
inline constexpr float kFixtureExpectedOut[12] = {0.2003927f, 0.9779503f, -0.51464258f, 0.25095997f, 0.59216296f, 1.0031119f, -1.030138f, 0.8652322f, 0.26374038f, -0.74179962f, -0.084741012f, 0.30340905f};
inline constexpr float kFixtureExpectedHist[60] = {-0.38f, 0.56f, 0.12f, 0.07f, -0.3f, -0.58f, -0.03f, -0.4f, 0.33f, -0.55f, -0.41f, -0.55f, 0.38f, 0.38f, 0.38f, -0.08f, -0.02f, -0.19f, 0.49f, 0.26f, -0.42f, 0.02f, -0.185f, 0.12f, 0.11f, -0.285f, -0.09f, -0.165f, 0.44f, -0.41f, 0.07f, -0.345f, 0.175f, 0.42f, 0.065f, -0.27f, 0.18f, 0.025f, 0.105f, 0.305f, -0.57f, 0.07f, 0.23f, 0.065f, -0.08f, -0.375f, -0.585f, -0.69f, -0.315f, 0.565f, -0.61f, -0.085f, 0.355f, -0.24f, -0.26f, -0.16f, 0.105f, 0.575f, -0.615f, 0.2f};
inline constexpr float kFixtureExpectedState[16] = {0.033017195f, 0.064340822f, 0.0088538209f, -0.045322511f, -0.054573419f, 0.059377431f, -0.029885348f, 0.089721102f, 0.0036932847f, -0.012259008f, -0.00064425502f, -0.0091475976f, 3.290826e-05f, -0.0098051406f, -0.0016889218f, -9.8674723e-05f};
inline constexpr float kFixtureExpectedY[12] = {0.082243934f, -0.028954866f, -0.017118431f, -0.016117516f, 0.090131229f, -0.057825641f, -0.0084105695f, -0.01185745f, 0.078941717f, -0.0038697542f, -0.033539462f, -0.018055677f};

struct RefResult {
    float out[kRows * kEmbd] = {};
    float hist[(kConvWidth - 1) * kConvDim] = {};
    float state[kHeads * kHeadDim * kState] = {};
    float y[kRows * kInner] = {};
};

// Host scalar reference of the Mamba-2 layer using the backend's own scalar dt/step helpers (dt_fn, step_fn). The
// reference is written directly from the documented math (not from the kernels) and its expected outputs were
// generated independently in Python float64.
template <typename DtFn, typename StepFn>
inline RefResult reference_forward(DtFn dt_fn, StepFn step_fn) {
    RefResult res;
    float proj[kRows * kInProj] = {};
    for (int t = 0; t < kRows; ++t)
        for (int r = 0; r < kInProj; ++r) {
            float acc = 0.0f;
            for (int j = 0; j < kEmbd; ++j) acc += kFixtureX[t * kEmbd + j] * kFixtureInProj[r * kEmbd + j];
            proj[t * kInProj + r] = acc;
        }
    float hist[(kConvWidth - 1) * kConvDim];
    std::memcpy(hist, kFixtureHist0, sizeof(hist));
    float xbc[kRows * kConvDim] = {};
    for (int t = 0; t < kRows; ++t) {
        for (int c = 0; c < kConvDim; ++c) {
            float acc = kFixtureConvBias[c];
            for (int k = 0; k < kConvWidth; ++k) {
                const int pos = t + k;  // sequence = [hist; raw]
                float in;
                if (pos < kConvWidth - 1) in = hist[pos * kConvDim + c];
                else in = proj[(pos - (kConvWidth - 1)) * kInProj + kInner + c];
                acc += kFixtureConvW[c * kConvWidth + k] * in;
            }
            xbc[t * kConvDim + c] = acc / (1.0f + std::exp(-acc));
        }
    }
    // new history = last (K-1) rows of [hist; raw]
    for (int r = 0; r < kConvWidth - 1; ++r) {
        const int pos = kRows + r;  // index in [hist; raw] of the row to keep
        for (int c = 0; c < kConvDim; ++c) {
            if (pos < kConvWidth - 1) res.hist[r * kConvDim + c] = hist[pos * kConvDim + c];
            else res.hist[r * kConvDim + c] = proj[(pos - (kConvWidth - 1)) * kInProj + kInner + c];
        }
    }
    float state[kHeads * kHeadDim * kState];
    std::memcpy(state, kFixtureState0, sizeof(state));
    float y[kRows * kInner] = {};
    for (int t = 0; t < kRows; ++t) {
        for (int h = 0; h < kHeads; ++h) {
            const int g = h / (kHeads / kGroups);
            const float dt = dt_fn(proj[t * kInProj + kInner + kConvDim + h], kFixtureDtBias[h]);
            const float dA = std::exp(dt * kFixtureSsmA[h]);
            for (int p = 0; p < kHeadDim; ++p) {
                const float xv = xbc[t * kConvDim + h * kHeadDim + p];
                const float dtx = dt * xv;
                float acc = 0.0f;
                for (int n = 0; n < kState; ++n) {
                    const float b = xbc[t * kConvDim + kInner + g * kState + n];
                    const float c = xbc[t * kConvDim + kInner + kGroups * kState + g * kState + n];
                    const int idx = (h * kHeadDim + p) * kState + n;
                    state[idx] = step_fn(state[idx], dA, dtx, b);
                    acc = std::fmaf(state[idx], c, acc);
                }
                y[t * kInner + h * kHeadDim + p] = std::fmaf(kFixtureSsmD[h], xv, acc);
            }
        }
    }
    std::memcpy(res.state, state, sizeof(state));
    std::memcpy(res.y, y, sizeof(y));
    // gated group RMSNorm then out projection
    float yn[kRows * kInner] = {};
    const int gs = kInner / kGroups;
    for (int t = 0; t < kRows; ++t) {
        for (int g = 0; g < kGroups; ++g) {
            float ss = 0.0f;
            for (int i = 0; i < gs; ++i) {
                const int c = g * gs + i;
                const float zv = proj[t * kInProj + c];
                const float v = y[t * kInner + c] * (zv / (1.0f + std::exp(-zv)));
                ss = std::fmaf(v, v, ss);
            }
            const float scale = 1.0f / std::sqrt(ss / static_cast<float>(gs) + kEps);
            for (int i = 0; i < gs; ++i) {
                const int c = g * gs + i;
                const float zv = proj[t * kInProj + c];
                const float v = y[t * kInner + c] * (zv / (1.0f + std::exp(-zv)));
                yn[t * kInner + c] = v * scale * kFixtureSsmNorm[c];
            }
        }
    }
    for (int t = 0; t < kRows; ++t) {
        for (int o = 0; o < kEmbd; ++o) {
            float acc = 0.0f;
            for (int c = 0; c < kInner; ++c) acc += kFixtureOutW[o * kInner + c] * yn[t * kInner + c];
            res.out[t * kEmbd + o] = acc;
        }
    }
    return res;
}

inline constexpr float kExpectedDtHead0Row0 = 4.53988992e-05f;   // softplus(-10), must NOT be clamped

}  // namespace basalt::backend::arch::mamba_test
