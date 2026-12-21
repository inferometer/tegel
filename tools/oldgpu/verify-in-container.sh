#!/usr/bin/env bash
# verify-in-container.sh - full C1 toolchain verification inside the Inferrum dev container.
#
# Checks the distro toolchain versions and builds/runs the scoped legacy (CUDA 12.9, sm_60..86)
# and modern (CUDA 13.0, sm_75/80/86) backend configurations from clean throwaway build dirs.
# Run inside the container: bash tools/oldgpu/verify-in-container.sh
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "== container OS / libc / compiler / tools"
. /etc/os-release
echo "os: ${PRETTY_NAME}"
echo "glibc: $(ldd --version | head -n1)"
echo "g++-13: $(/usr/bin/g++-13 --version | head -n1)"
echo "g++ default: $(/usr/bin/g++ --version | head -n1)"
echo "cmake: $(/usr/bin/cmake --version | head -n1)"
echo "ninja: $(/usr/bin/ninja --version)"
echo "python3: $(python3 --version)"
echo "numpy: $(python3 -c 'import numpy; print(numpy.__version__)')"

bash "$repo/tools/oldgpu/setup-cuda-overlays.sh"

# Prove the overlays use pristine (unpatched) CUDA headers, not the host's patched headers.
echo "== clean-header provenance"
for tc in cuda-12.9 cuda-13.0; do
  overlay="${INFERRUM_TOOLKIT_OVERLAY_DIR:-/opt/inferrum/toolkits}/${tc}-clean/bin/nvcc"
  echo "$tc: $("$overlay" --version | grep 'release ' | head -n1)"
  sha256sum "${overlay%/bin/nvcc}/targets/x86_64-linux/include/crt/math_functions.h"
done

for profile in legacy modern; do
  echo "================================================================"
  echo "== profile: $profile"
  echo "================================================================"
  build="$(mktemp -d "/tmp/inferrum-verify-${profile}.XXXXXX")"
  echo "build dir: $build"
  bash "$repo/tools/oldgpu/build-profile.sh" "$profile" "$build"
done
echo "verify-in-container: OK"
