#!/usr/bin/env bash
# tests/dense/run_host_tests.sh - build and run the dense backend plan/extension host tests (CPU only, no GPU).
#
# Configures the selected old-GPU profile with /usr/bin/cmake, always refreshes the generated backend registration
# (CMake's CONFIGURE_DEPENDS glob), builds every generated builtin backend library (modern: turing+ampere; legacy:
# pascal+volta+turing+ampere) plus the CMake target `dense_backend_plan_test` (which links the profile's backend
# libraries through tegel_link_backends), then runs the test both directly and through ctest with device_index = -1
# (no CUDA runtime/GPU calls).
# Usage: tests/dense/run_host_tests.sh [modern|legacy]
# Environment overrides: BUILD_ROOT (the build folder), CUDA_12_9_ROOT or CUDA_13_0_ROOT (the toolkit), CXX, CC, JOBS.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
profile="${1:-modern}"
build_dir="${BUILD_ROOT:-${TMPDIR:-/tmp}/tegel-dense-${profile}}"

if [[ "${profile}" == "modern" ]]; then
  cuda_root="${CUDA_13_0_ROOT:-$HOME/opt/cuda-13.0}"
  cxx="$(command -v "${CXX:-g++}" || echo g++)"
  cc="$(command -v "${CC:-gcc}" || echo gcc)"
  cuda_compiler="${cuda_root}/bin/nvcc"
  archs="75-real;80-real;86-real"
  config=( -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="${cuda_compiler}" -DTEGEL_PROFILE=modern
           -DCMAKE_C_COMPILER="${cc}" -DCMAKE_CXX_COMPILER="${cxx}" -DCMAKE_CUDA_HOST_COMPILER="${cxx}"
           -DCMAKE_CUDA_ARCHITECTURES="${archs}" -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON )
elif [[ "${profile}" == "legacy" ]]; then
  cuda_root="${CUDA_12_9_ROOT:-$HOME/opt/cuda-12.9}"
  cxx="$(command -v "${CXX:-g++-13}" || echo g++-13)"
  cc="$(command -v "${CC:-gcc-13}" || echo gcc-13)"
  cuda_compiler="${cuda_root}/bin/nvcc"
  config=( -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="${cuda_compiler}"
           -DCMAKE_C_COMPILER="${cc}" -DCMAKE_CXX_COMPILER="${cxx}"
           -DCMAKE_CUDA_HOST_COMPILER="${cxx}" -DTEGEL_PROFILE=legacy -DBASALT_PYTHON_ENV=OFF
           -DBUILD_TESTING=ON )
else
  echo "unknown profile '${profile}' (expected modern or legacy)" >&2
  exit 2
fi

# Always (re)configure: CONFIGURE_DEPENDS must regenerate builtin_backends.inc before it is read below (a cached
# build dir may predate a backend family directory or list different families).
/usr/bin/cmake -S "${repo_dir}" -B "${build_dir}" -G Ninja "${config[@]}" >/dev/null

# Build every backend library listed in the generated registration include so the registry's builtin table links
# (modern lists turing+ampere; legacy lists pascal+volta+turing+ampere), then the dense test target itself.
mapfile -t families < <(sed -n 's/^BASALT_BUILT_BACKEND(\(.*\))$/\1/p' "${build_dir}/generated/builtin_backends.inc" 2>/dev/null || true)
targets=()
for fam in "${families[@]}"; do
  targets+=("basalt_backend_${fam}")
done
if [[ ${#targets[@]} -eq 0 ]]; then
  echo "no builtin backend entries found in ${build_dir}/generated/builtin_backends.inc" >&2
  exit 1
fi
targets+=(dense_backend_plan_test)

/usr/bin/cmake --build "${build_dir}" -j "${JOBS:-4}" --target "${targets[@]}"

# Run directly (explicit failure detail), then through ctest to verify the CMake test registration/label as well.
"${build_dir}/dense_backend_plan_test"
/usr/bin/ctest --test-dir "${build_dir}" -R '^dense_backend_plan_test$' --output-on-failure
