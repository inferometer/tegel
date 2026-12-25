#!/usr/bin/env bash
# tests/backend/arch/pascal/run_host_tests.sh - build the legacy backend libs and run the Pascal host-only tests.
#
# Pascal (sm_60/sm_61) exists only in the CUDA 12.9 legacy profile; CUDA 13's modern profile excludes these sources
# by design (cmake/backend_targets.cmake). T1's CMake test glob only covers tests/backend/*_test.cpp (top level), so
# this arch test is standalone (same convention as tests/backend/arch/ampere/run_host_tests.sh).
# Usage:
#   tests/backend/arch/pascal/run_host_tests.sh [legacy]
# Environment overrides: BUILD_ROOT (the build folder), CUDA_12_9_ROOT (the toolkit), CXX, CC.
# No GPU is used: only CPU compilation/configuration and host-only test execution (device_index = -1).
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
profile="${1:-legacy}"
build_dir="${BUILD_ROOT:-${TMPDIR:-/tmp}/tegel-backend-legacy}"

if [[ "${profile}" != "legacy" ]]; then
  echo "Pascal/Volta backends are legacy-profile only (CUDA 12.9 sm_60/61/70/72); got profile '${profile}'" >&2
  exit 2
fi

cuda_root="${CUDA_12_9_ROOT:-$HOME/opt/cuda-12.9}"
cxx="$(command -v "${CXX:-g++-13}" || echo g++-13)"
cc="$(command -v "${CC:-gcc-13}" || echo gcc-13)"
cuda_compiler="${cuda_root}/bin/nvcc"
config=( -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="${cuda_compiler}"
         -DCMAKE_C_COMPILER="${cc}" -DCMAKE_CXX_COMPILER="${cxx}"
         -DCMAKE_CUDA_HOST_COMPILER="${cxx}" -DTEGEL_PROFILE=legacy -DBASALT_PYTHON_ENV=OFF
         -DBUILD_TESTING=ON )

# Always (re)configure: CMake's CONFIGURE_DEPENDS glob must pick up newly added arch sources before
# builtin_backends.inc is read below (a cached build dir may predate the pascal/volta directories).
/usr/bin/cmake -S "${repo_dir}" -B "${build_dir}" -G Ninja "${config[@]}" >/dev/null

# Build every backend library listed in the generated registration include so registry.cpp's builtin table links
# (the generated include lists pascal, volta and ampere in the legacy profile).
mapfile -t families < <(sed -n 's/^BASALT_BUILT_BACKEND(\(.*\))$/\1/p' "${build_dir}/generated/builtin_backends.inc" 2>/dev/null || true)
targets=()
backend_libs=()
for fam in "${families[@]}"; do
  targets+=("basalt_backend_${fam}")
  backend_libs+=("${build_dir}/libbasalt_backend_${fam}.a")
done
if [[ ${#targets[@]} -eq 0 ]]; then
  echo "no builtin backend entries found in ${build_dir}/generated/builtin_backends.inc" >&2
  exit 1
fi
/usr/bin/cmake --build "${build_dir}" -j 4 --target "${targets[@]}"

out="${build_dir}/pascal_host_test"
"${cxx}" -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -I "${repo_dir}/include" -I "${repo_dir}/src" -I "${build_dir}/generated" \
  "${repo_dir}/tests/backend/arch/pascal/pascal_host_test.cpp" \
  -Wl,--start-group \
  "${backend_libs[@]}" \
  "${build_dir}/libbasalt_backend_common.a" \
  "${build_dir}/libplatform.a" \
  -Wl,--end-group \
  -L "${cuda_root}/targets/x86_64-linux/lib" -Wl,-rpath,"${cuda_root}/targets/x86_64-linux/lib" \
  -lcudart -ldl -lpthread -lrt \
  -o "${out}"
"${out}"
