#!/usr/bin/env bash
# tests/dense/run_host_tests.sh - build the Ampere backend + dense backend plan host tests (CPU only, no GPU).
#
# T1's cmake/backend_targets.cmake only globs tests/backend/*_test.cpp, and cmake/model_libs.cmake does not yet list
# this test (T5 reports the CMake hook needed).  This standalone script mirrors tests/backend/arch/ampere/run_host_tests.sh:
# configure the profile if needed, build basalt_backend_ampere, compile the test against the static backend libs, and run it
# with device_index = -1 (no CUDA runtime calls).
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

cxx="${CXX:-${cxx_default}}"

if [[ ! -f "${build_dir}/build.ninja" ]]; then
  /usr/bin/cmake -S "${repo_dir}" -B "${build_dir}" -G Ninja "${config[@]}"
fi
/usr/bin/cmake --build "${build_dir}" -j 4 --target basalt_backend_ampere

out="${build_dir}/dense_backend_plan_test"
"${cxx}" -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -I "${repo_dir}/include" -I "${repo_dir}/src" -I "${repo_dir}/tests" -I "${repo_dir}/tests/backend" \
  -I "${build_dir}/generated" \
  "${repo_dir}/tests/dense/backend_plan_test.cpp" \
  -Wl,--start-group \
  "${build_dir}/libbasalt_backend_ampere.a" \
  "${build_dir}/libbasalt_backend_common.a" \
  "${build_dir}/libplatform.a" \
  -Wl,--end-group \
  -L "${cuda_root}/targets/x86_64-linux/lib" -Wl,-rpath,"${cuda_root}/targets/x86_64-linux/lib" \
  -lcudart -ldl -lpthread -lrt \
  -o "${out}"
"${out}"
