#!/usr/bin/env bash
# build-profile.sh - configure, build and run the Inferrum legacy/modern backend toolchain
# inside the dev container.
#
# Usage (inside the container): bash tools/oldgpu/build-profile.sh <legacy|modern> [build-dir]
# Default build dir: <repo>/build-<profile>. Pass e.g. /tmp/inferrum-build-legacy for a throwaway build.
#
# Legacy uses the clean-header CUDA 12.9 overlay (/opt/inferrum/toolkits/cuda-12.9-clean/bin/nvcc),
# modern uses CUDA 13.0 (/opt/inferrum/toolkits/cuda-13.0-clean/bin/nvcc), both with distro
# /usr/bin/g++-13 and /usr/bin/gcc-13 (no host-extracted compiler, no host-patched headers).
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <legacy|modern> [build-dir]" >&2
  exit 2
fi
profile="$1"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
build="${2:-$repo/build-$profile}"
toolkits="${INFERRUM_TOOLKIT_OVERLAY_DIR:-/opt/inferrum/toolkits}"

case "$profile" in
  legacy)
    nvcc="$toolkits/cuda-12.9-clean/bin/nvcc"
    cuobjdump="$toolkits/cuda-12.9-clean/bin/cuobjdump"
    ;;
  modern)
    nvcc="$toolkits/cuda-13.0-clean/bin/nvcc"
    cuobjdump="$toolkits/cuda-13.0-clean/bin/cuobjdump"
    ;;
  *)
    echo "unknown profile '$profile' (expected legacy or modern)" >&2
    exit 2
    ;;
esac

if [ ! -x "$nvcc" ] || [ ! -x "$cuobjdump" ]; then
  bash "$repo/tools/oldgpu/setup-cuda-overlays.sh"
fi

cmake_bin="${CMAKE:-/usr/bin/cmake}"
cc="${CC:-/usr/bin/gcc-13}"
cxx="${CXX:-/usr/bin/g++-13}"
jobs="${JOBS:-$(nproc)}"

"$cmake_bin" -S "$repo" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$cc" \
  -DCMAKE_CXX_COMPILER="$cxx" \
  -DCMAKE_CUDA_COMPILER="$nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$cxx" \
  -DINFERRUM_PROFILE="$profile" \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON

targets=(
  basalt_backend_common
  basalt_backend_turing
  basalt_backend_ampere
  backend_backend_caps_test
  backend_backend_codec_test
  backend_backend_drafter_test
  backend_backend_ext_test
  backend_backend_plan_test
  backend_backend_registry_test
  backend_host_gating_test
  backend_zha_test
  inferrum_arch_probe
)
if [ "$profile" = legacy ]; then
  targets+=(basalt_backend_pascal basalt_backend_volta)
fi
targets+=(dense_backend_plan_test)

"$cmake_bin" --build "$build" -j "$jobs" --target "${targets[@]}"

for test in \
  backend_backend_caps_test \
  backend_backend_codec_test \
  backend_backend_drafter_test \
  backend_backend_ext_test \
  backend_backend_plan_test \
  backend_backend_registry_test \
  backend_host_gating_test \
  backend_zha_test; do
  echo "== $test"
  "$build/$test"
done

echo "== dense_backend_plan_test"
"$build/dense_backend_plan_test"

python3 "$repo/tools/backend/check_arch_coverage.py" \
  --profile "$profile" --cuobjdump "$cuobjdump" "$build/inferrum_arch_probe"
