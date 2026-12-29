// tests/oldgpu/staged_build.cpp - src/oldgpu/staged_model.hpp compiled with a stage: the cards' second stage and the cell
// copies take the same calls as the host test's. Nothing here runs.
#include "fake_stage.hpp"
#include "oldgpu/staged_model.hpp"

namespace basalt::oldgpu {
template class Staged<test::FakeStage>;
}  // namespace basalt::oldgpu
