#!/usr/bin/env bash
# tests/backend/arch/turing/run_host_tests.sh - build basalt_backend_turing (+ basalt_backend_ampere for the
# mixed sm86+sm75 tests) and run the Turing host-only tests.
#
# T1's cmake/backend_targets.cmake only globs tests/backend/*_test.cpp (top level), so this arch test is standalone.
# Usage:
#   tests/backend/arch/turing/run_host_tests.sh [modern|legacy]
# Environment overrides: BUILD_ROOT (default /tmp/opencode/infero-t6-<profile>-build), CXX, CC.
# No GPU is used: only CPU compilation/configuration, cuobjdump cubin inspection and host-only test execution
# (device_index = -1).
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
profile="${1:-modern}"
build_dir="${BUILD_ROOT:-/tmp/opencode/infero-t6-${profile}-build}"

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

# Always (re)configure: CMake's CONFIGURE_DEPENDS glob must pick up arch sources before builtin_backends.inc is read
# below (a cached build dir may predate the pascal/volta/turing directories or list different backend families).
/usr/bin/cmake -S "${repo_dir}" -B "${build_dir}" -G Ninja "${config[@]}" >/dev/null

# Build every backend library listed in the generated registration include so registry.cpp's builtin table links
# (modern lists turing+ampere; legacy lists pascal+volta+turing+ampere).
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
# Build every backend library listed in the generated registration include so registry.cpp's builtin table links
# (legacy lists ampere/turing/pascal/volta; modern lists ampere/turing).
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

# Verify basalt_backend_turing contains sm_75 cubins and nothing else (no sm_60/61/70/72/80/86 cubins).
if command -v python3 >/dev/null 2>&1 && [[ -f "${cuda_root}/bin/cuobjdump" ]]; then
  python3 "${repo_dir}/tools/backend/check_arch_coverage.py" --arches 75 \
    --forbid 60,61,70,72,80,86,89,90,100,103,110,120,121 \
    --cuobjdump "${cuda_root}/bin/cuobjdump" "${build_dir}/libbasalt_backend_turing.a"
fi

out="${build_dir}/turing_host_test"
"${cxx}" -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -I "${repo_dir}/include" -I "${repo_dir}/src" -I "${build_dir}/generated" \
  "${repo_dir}/tests/backend/arch/turing/turing_host_test.cpp" \
  -Wl,--start-group \
  "${backend_libs[@]}" \
  "${build_dir}/libbasalt_backend_common.a" \
  "${build_dir}/libplatform.a" \
  -Wl,--end-group \
  -L "${cuda_root}/targets/x86_64-linux/lib" -Wl,-rpath,"${cuda_root}/targets/x86_64-linux/lib" \
  -lcudart -ldl -lpthread -lrt \
  -o "${out}"
"${out}"
