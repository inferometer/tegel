#!/usr/bin/env bash
# tests/backend/run_host_tests.sh - standalone host build+run of the backend core boundary tests (no CMake/GPU needed).
#
# T0 standalone path: compiles the backend core sources and tests with the host compiler (default /usr/bin/g++,
# C++20). T1 later wires the same files into cmake/backend_targets.cmake / basalt_cpu_test.
# Usage: tests/backend/run_host_tests.sh [--filter <name>]
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cxx="${CXX:-/usr/bin/g++}"
build_dir="${BACKEND_TEST_BUILD_DIR:-/tmp/opencode/inferrum-backend-tests}"
mkdir -p "${build_dir}"

sources=(
  "${repo_dir}/src/backend/registry.cpp"
  "${repo_dir}/src/backend/device.cpp"
  "${repo_dir}/src/backend/plan.cpp"
  "${repo_dir}/src/backend/common/codec_common.cpp"
  "${repo_dir}/src/backend/common/cpu_bridge.cpp"
  "${repo_dir}/tests/backend/backend_suite_main.cpp"
  "${repo_dir}/tests/backend/backend_registry_test.cpp"
  "${repo_dir}/tests/backend/backend_caps_test.cpp"
  "${repo_dir}/tests/backend/backend_plan_test.cpp"
  "${repo_dir}/tests/backend/backend_ext_test.cpp"
)

echo "building backend_core_tests with ${cxx}"
"${cxx}" -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
  -I "${repo_dir}/include" -I "${repo_dir}/src" \
  "${sources[@]}" -o "${build_dir}/backend_core_tests"

# Public backend headers must stay free of CUDA/model headers (D7 / layering rule).
if grep -rnE '#[[:space:]]*include[[:space:]]*[<"](cuda|cuda_runtime|cublas|cuda_runtime_api)\.h[>"]' \
    "${repo_dir}/include/basalt/backend"; then
  echo "FAIL: CUDA header included in include/basalt/backend" >&2
  exit 1
fi
if grep -rnE '#[[:space:]]*include[[:space:]]*"(basalt/)?models/' "${repo_dir}/include/basalt/backend" \
    "${repo_dir}/src/backend"; then
  echo "FAIL: model header included in backend core" >&2
  exit 1
fi

# Every public backend header must compile standalone (catches missing includes and accidental CUDA types).
headers=(
  result.hpp types.hpp backend.hpp op_info.hpp device.hpp ops.hpp plan.hpp ext.hpp compat.hpp
  cuda/arch.hpp
  stages/attention.hpp stages/moe.hpp stages/ffn.hpp stages/mixer.hpp stages/prompt.hpp stages/verify.hpp
  stages/head.hpp stages/drafter.hpp stages/quant.hpp stages/vision.hpp stages/cpu.hpp
)
tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT
for header in "${headers[@]}"; do
  printf '#include "basalt/backend/%s"\n' "${header}" > "${tmp_dir}/check.cpp"
  "${cxx}" -std=c++20 -Wall -Wextra -Wpedantic -Werror -fsyntax-only -I "${repo_dir}/include" \
    "${tmp_dir}/check.cpp"
done
echo "headers standalone: ${#headers[@]} ok"

# Internal/helper headers compile standalone too (cpu_bridge needs src include path).
printf '#include "backend/common/cpu_bridge.hpp"\n' > "${tmp_dir}/check.cpp"
"${cxx}" -std=c++20 -Wall -Wextra -Wpedantic -Werror -fsyntax-only -I "${repo_dir}/include" -I "${repo_dir}/src" \
  "${tmp_dir}/check.cpp"

"${build_dir}/backend_core_tests" "$@"

# Generated registration hook check: one BASALT_BUILT_BACKEND(<name>) line per per-arch backend library, expanded
# explicitly by registry.cpp (the CMake build generates <build>/generated/builtin_backends.inc and puts it on the
# include path).
gen_dir="${build_dir}/generated_inc"
mkdir -p "${gen_dir}"
printf 'BASALT_BUILT_BACKEND(pascal)\nBASALT_BUILT_BACKEND(ampere)\n' > "${gen_dir}/builtin_backends.inc"
"${cxx}" -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
  -I "${repo_dir}/include" -I "${repo_dir}/src" -I "${gen_dir}" \
  "${repo_dir}/src/backend/registry.cpp" "${repo_dir}/src/backend/device.cpp" \
  "${repo_dir}/tests/backend/backend_builtin_registry_test.cpp" \
  -o "${build_dir}/backend_builtin_registry_tests"
"${build_dir}/backend_builtin_registry_tests"
