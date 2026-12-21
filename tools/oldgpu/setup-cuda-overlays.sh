#!/usr/bin/env bash
# setup-cuda-overlays.sh - create clean-header CUDA toolkit overlay roots inside the Inferrum container.
#
# The host toolkits are mounted read-only at /opt/cuda-12.9 and /opt/cuda-13.0. On the kengamine host
# both toolkits have crt/math_functions.h patched for Ubuntu 26.04 glibc >= 2.41 (C23 cospi/sinpi/rsqrt
# with noexcept); Ubuntu 24.04 (glibc 2.39) does not need that patch. This script builds an overlay
# toolkit root under $INFERRUM_TOOLKIT_OVERLAY_DIR/<name>-clean whose crt/math_functions.h is the
# pristine NVIDIA header and whose other files symlink into the read-only toolkit. Only bin/nvcc is
# copied (nvcc and CMake resolve the toolkit root relative to nvcc's real path); every other file is
# a symlink, so the overlay costs ~30 MB per toolkit.
#
# Usage (inside the container): bash tools/oldgpu/setup-cuda-overlays.sh
set -euo pipefail

overlay_parent="${INFERRUM_TOOLKIT_OVERLAY_DIR:-/opt/inferrum/toolkits}"
cuda12="${CUDA_12_9_ROOT:-/opt/cuda-12.9}"
cuda13="${CUDA_13_0_ROOT:-/opt/cuda-13.0}"

header_has_c23_exception() {
  grep -Eq '(rsqrtf?\([^)]*\)|sinpif?\([^)]*\)|cospif?\([^)]*\))[[:space:]]+(__THROW|noexcept)' "$1"
}

clean_header() {
  local toolkit="$1" out="$2"
  local crt="$toolkit/targets/x86_64-linux/include/crt"
  local h="$crt/math_functions.h"
  [ -f "$h" ] || {
    echo "setup-cuda-overlays: $toolkit has no targets/x86_64-linux/include/crt/math_functions.h" >&2
    return 1
  }

  # Prefer an unpatched backup beside the host header (e.g. math_functions.h.orig-inferrum / .orig-haru).
  local backup
  for backup in "$crt"/math_functions.h.orig*; do
    [ -f "$backup" ] || continue
    if ! header_has_c23_exception "$backup"; then
      cp "$backup" "$out"
      echo "setup-cuda-overlays: $toolkit: pristine header from $(basename "$backup")"
      return 0
    fi
  done

  # Clean toolkit (e.g. fresh install): the header is already pristine.
  if ! header_has_c23_exception "$h"; then
    cp "$h" "$out"
    echo "setup-cuda-overlays: $toolkit: header is already pristine"
    return 0
  fi

  # Host header carries the glibc >= 2.41 C23 fix (__THROW / noexcept (true)); strip it to get the
  # upstream NVIDIA header for Ubuntu 24.04. This handles CUDA 12.9's six functions and CUDA 13's
  # rsqrt/rsqrtf variant.
  python3 - "$h" "$out" <<'PY'
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
pat = re.compile(
    r"(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float)\s+"
    r"(?:rsqrt|rsqrtf|sinpi|sinpif|cospi|cospif)\([^)]*\))\s+"
    r"(?:__THROW|noexcept\s*\(\s*true\s*\))\s*;"
)
text, n = pat.subn(r"\1;", text)
if n == 0:
    raise SystemExit("setup-cuda-overlays: could not reverse the host math_functions.h patch")
open(dst, "w").write(text)
print(f"setup-cuda-overlays: stripped {n} host glibc-C23 exception specifier(s) from math_functions.h")
PY
}

make_overlay() {
  local toolkit="$1" name="$2"
  local overlay="$overlay_parent/${name}-clean"
  [ -d "$toolkit" ] || {
    echo "setup-cuda-overlays: CUDA toolkit $toolkit is not mounted; see docs/oldgpu/TOOLCHAIN.md" >&2
    return 1
  }
  [ -x "$toolkit/bin/nvcc" ] || {
    echo "setup-cuda-overlays: $toolkit/bin/nvcc is missing" >&2
    return 1
  }

  # Only ever delete the overlay directory we create under the configured overlay parent.
  case "$overlay" in
    "$overlay_parent"/cuda-*-clean) ;;
    *) echo "setup-cuda-overlays: refusing to clean unexpected path $overlay" >&2; return 1 ;;
  esac
  rm -rf "$overlay"
  mkdir -p "$overlay/bin" \
           "$overlay/targets/x86_64-linux/include/crt"

  cp "$toolkit/bin/nvcc" "$overlay/bin/nvcc"
  chmod +x "$overlay/bin/nvcc"

  local f b
  for f in "$toolkit"/bin/*; do
    b="$(basename "$f")"
    [ "$b" = nvcc ] && continue
    ln -s "$f" "$overlay/bin/$b"
  done

  # Top-level entries except bin/include/targets (rebuilt below). lib64 is a symlink to
  # targets/x86_64-linux/lib in the NVIDIA toolkit and is recreated relative to the overlay.
  for f in "$toolkit"/*; do
    b="$(basename "$f")"
    case "$b" in
      bin|include|targets|lib64) continue ;;
    esac
    ln -s "$f" "$overlay/$b"
  done
  ln -s targets/x86_64-linux/lib "$overlay/lib64"

  # targets/: mirror everything except the x86_64-linux include tree, which gets the clean header.
  mkdir -p "$overlay/targets" "$overlay/targets/x86_64-linux" "$overlay/targets/x86_64-linux/include"
  for f in "$toolkit"/targets/*; do
    b="$(basename "$f")"
    [ "$b" = x86_64-linux ] && continue
    ln -s "$f" "$overlay/targets/$b"
  done
  for f in "$toolkit"/targets/x86_64-linux/*; do
    b="$(basename "$f")"
    [ "$b" = include ] && continue
    ln -s "$f" "$overlay/targets/x86_64-linux/$b"
  done
  for f in "$toolkit"/targets/x86_64-linux/include/*; do
    b="$(basename "$f")"
    [ "$b" = crt ] && continue
    ln -s "$f" "$overlay/targets/x86_64-linux/include/$b"
  done
  for f in "$toolkit"/targets/x86_64-linux/include/crt/*; do
    b="$(basename "$f")"
    case "$b" in
      math_functions.h|math_functions.h.orig*) continue ;;
    esac
    ln -s "$f" "$overlay/targets/x86_64-linux/include/crt/$b"
  done
  ln -s targets/x86_64-linux/include "$overlay/include"

  clean_header "$toolkit" "$overlay/targets/x86_64-linux/include/crt/math_functions.h"

  # Sanity: the copied nvcc runs and resolves its root at the overlay.
  "$overlay/bin/nvcc" --version | grep -q 'Cuda compilation tools'
  if header_has_c23_exception "$overlay/targets/x86_64-linux/include/crt/math_functions.h"; then
    echo "setup-cuda-overlays: clean header still has a C23 exception specifier" >&2
    return 1
  fi
  echo "setup-cuda-overlays: ready $overlay ($(basename "$("$overlay/bin/nvcc" --version | grep 'release ' | head -n1 | sed 's/.*release //')"))"
}

mkdir -p "$overlay_parent"
make_overlay "$cuda12" cuda-12.9
make_overlay "$cuda13" cuda-13.0
