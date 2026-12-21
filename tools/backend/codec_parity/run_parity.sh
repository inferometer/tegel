#!/usr/bin/env bash
# tools/backend/codec_parity/run_parity.sh - standalone host build+run of backend_codec_test (no CMake/GPU).
# Usage: [CXX=/path/g++] [SAN=1] tools/backend/codec_parity/run_parity.sh
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cxx="${CXX:-/home/shogo/opt/gcc-13-local/bin/g++-13}"
if [ ! -x "${cxx}" ]; then cxx="$(command -v g++ || command -v /usr/bin/g++)"; fi
build_dir="${CODEC_TEST_BUILD_DIR:-/tmp/opencode/inferrum-codec-parity}"
mkdir -p "${build_dir}"

flags=(-std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -I "${repo_dir}/include" -I "${repo_dir}/src" -I "${repo_dir}/tests/backend")
if [ "${SAN:-0}" != "0" ]; then
  flags=(-std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror
         -I "${repo_dir}/include" -I "${repo_dir}/src" -I "${repo_dir}/tests/backend")
fi

"${cxx}" "${flags[@]}" \
  "${repo_dir}/tests/backend/backend_codec_test.cpp" \
  "${repo_dir}/src/backend/registry.cpp" \
  "${repo_dir}/src/backend/device.cpp" \
  "${repo_dir}/src/backend/plan.cpp" \
  "${repo_dir}/src/backend/common/codec_common.cpp" \
  "${repo_dir}/src/backend/common/cpu_bridge.cpp" \
  "${repo_dir}/src/backend/common/codec/profile.cpp" \
  "${repo_dir}/src/backend/common/codec/reference.cpp" \
  "${repo_dir}/src/backend/common/codec/kv_reference.cpp" \
  "${repo_dir}/src/backend/common/codec/codec_ops.cpp" \
  -o "${build_dir}/backend_codec_test"

"${build_dir}/backend_codec_test"
