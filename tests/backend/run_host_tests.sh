#!/usr/bin/env bash
# tests/backend/run_host_tests.sh - standalone host build+run of the backend core boundary tests (no CMake/GPU needed).
#
# T1's cmake/backend_targets.cmake compiles each tests/backend/*_test.cpp as its own executable linked against
# basalt_backend_common; the host tests below follow that convention (each owns main()). The generated-registry
# link check is intentionally named *_link.cpp (not *_test.cpp) because it defines fake arch::*::make_backend
# factories and needs a generated builtin_backends.inc on the include path.
# Usage: tests/backend/run_host_tests.sh [--filter <name>]
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cxx="${CXX:-/usr/bin/g++}"
build_dir="${BACKEND_TEST_BUILD_DIR:-${TMPDIR:-/tmp}/tegel-backend-tests}"
mkdir -p "${build_dir}"

common_sources=(
  "${repo_dir}/src/backend/registry.cpp"
  "${repo_dir}/src/backend/device.cpp"
  "${repo_dir}/src/backend/plan.cpp"
  "${repo_dir}/src/backend/common/codec_common.cpp"
  "${repo_dir}/src/backend/common/cpu_bridge.cpp"
  "${repo_dir}/src/backend/common/cpu_expert_engine.cpp"
  "${repo_dir}/src/backend/common/cpu_expert_avx2.cpp"
  "${repo_dir}"/src/backend/common/cpu_expert_rows_*.cpp
  "${repo_dir}/src/backend/common/zha/zha_host.cpp"
  "${repo_dir}/src/platform/cpu.cpp"
)

cxxflags=(-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -I "${repo_dir}/include" -I "${repo_dir}/src")

echo "building backend host tests with ${cxx}"
common_objs=()
for src in "${common_sources[@]}"; do
  obj="${build_dir}/$(basename "${src}" .cpp).o"
  extra_flags=()
  case "$(uname -m)/$(basename "${src}")" in
    x86_64/cpu_expert_avx2.cpp|x86_64/cpu_expert_rows_*) extra_flags=(-mavx2 -mfma -mf16c -mno-avx512f) ;;
  esac
  "${cxx}" "${cxxflags[@]}" "${extra_flags[@]}" -c "${src}" -o "${obj}"
  common_objs+=("${obj}")
done

for test in registry caps plan ext drafter cpu_expert cpu_expert_rows; do
  src="${repo_dir}/tests/backend/backend_${test}_test.cpp"
  bin="${build_dir}/backend_${test}_test"
  "${cxx}" "${cxxflags[@]}" -I "${repo_dir}/tests/backend" "${src}" "${common_objs[@]}" -o "${bin}"
  "${bin}" "$@"
done
# ZHA host test (layout/formula/restriction/reference checks; CUDA kernels tested by tegel_zha_gpu_test)
"${cxx}" "${cxxflags[@]}" -I "${repo_dir}/tests/backend" "${repo_dir}/tests/backend/zha_test.cpp" \
  "${common_objs[@]}" -o "${build_dir}/backend_zha_test"
"${build_dir}/backend_zha_test" "$@"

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
  stages/head.hpp stages/drafter.hpp stages/quant.hpp stages/vision.hpp stages/cpu.hpp stages/zha.hpp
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

# Generated registration hook check: one BASALT_BUILT_BACKEND(<name>) line per per-arch backend library, expanded
# explicitly by registry.cpp (CMake generates <build>/generated/builtin_backends.inc and puts it on the include path).
gen_dir="${build_dir}/generated_inc"
mkdir -p "${gen_dir}"
printf 'BASALT_BUILT_BACKEND(pascal)\nBASALT_BUILT_BACKEND(ampere)\n' > "${gen_dir}/builtin_backends.inc"
"${cxx}" "${cxxflags[@]}" -I "${gen_dir}" -c "${repo_dir}/src/backend/registry.cpp" \
  -o "${build_dir}/registry_generated_inc.o"
"${cxx}" "${cxxflags[@]}" -I "${repo_dir}/tests/backend" \
  "${repo_dir}/tests/backend/backend_builtin_registry_link.cpp" \
  "${build_dir}/registry_generated_inc.o" "${build_dir}/device.o" \
  -o "${build_dir}/backend_builtin_registry_link"
"${build_dir}/backend_builtin_registry_link"
