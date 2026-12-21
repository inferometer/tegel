#!/usr/bin/env bash
# tests/dense/run_host_tests.sh - build and run the dense backend plan/extension host tests (CPU only, no GPU).
#
# Configure (if needed) the selected old-GPU profile with /usr/bin/cmake, build the CMake target
# `dense_backend_plan_test` (it links the profile's backend libraries through inferrum_link_backends and compiles
# the qwen35 dense extension sources), and run it with device_index = -1 (no CUDA runtime/GPU calls).
# Usage: tests/dense/run_host_tests.sh [modern|legacy]
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
profile="${1:-modern}"
build_dir="${BUILD_ROOT:-/tmp/opencode/infero-t5-${profile}-build}"

if [[ "${profile}" == "modern" ]]; then
  cuda_root="/home/shogo/opt/cuda-13.0"
  cxx_default="/usr/bin/g++"
  cc_default="/usr/bin/gcc"
  cuda_compiler="${cuda_root}/bin/nvcc"
  archs="75-real;80-real;86-real"
  config=( -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="${cuda_compiler}" -DINFERRUM_PROFILE=modern
           -DCMAKE_CUDA_ARCHITECTURES="${archs}" -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON )
elif [[ "${profile}" == "legacy" ]]; then
  cuda_root="/home/shogo/opt/cuda-12.9"
  cxx_default="/home/shogo/opt/gcc-13-local/bin/g++-13"
  cc_default="/home/shogo/opt/gcc-13-local/bin/gcc-13"
  cuda_compiler="${cuda_root}/bin/nvcc"
  config=( -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="${cuda_compiler}"
           -DCMAKE_C_COMPILER="${cc_default}" -DCMAKE_CXX_COMPILER="${cxx_default}"
           -DCMAKE_CUDA_HOST_COMPILER="${cxx_default}" -DINFERRUM_PROFILE=legacy -DBASALT_PYTHON_ENV=OFF
           -DBUILD_TESTING=ON )
else
  echo "unknown profile '${profile}' (expected modern or legacy)" >&2
  exit 2
fi

if [[ ! -f "${build_dir}/build.ninja" ]]; then
  /usr/bin/cmake -S "${repo_dir}" -B "${build_dir}" -G Ninja "${config[@]}"
else
  # pick up new source files / CMake hook edits
  /usr/bin/cmake -S "${repo_dir}" -B "${build_dir}" >/dev/null
fi
/usr/bin/cmake --build "${build_dir}" -j 4 --target dense_backend_plan_test
"${build_dir}/dense_backend_plan_test"
