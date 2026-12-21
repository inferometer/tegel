# syntax=docker/dockerfile:1
# Inferrum dev container: Ubuntu 24.04 + distro g++-13, CMake, Ninja, Python 3 with numpy.
#
# CUDA 12.9 (legacy profile) and CUDA 13.0 (modern profile) are not baked into the image:
# they are read-only host bind mounts at /opt/cuda-12.9 and /opt/cuda-13.0 (see
# .devcontainer/devcontainer.json and tools/oldgpu/container.sh). tools/oldgpu/setup-cuda-overlays.sh
# creates lightweight clean-header overlay toolkit roots under /opt/inferrum/toolkits, so the
# container does not depend on a host-patched crt/math_functions.h.
FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

ENV DEBIAN_FRONTEND=noninteractive

# Ubuntu 24.04 ships GCC 13 (distro g++-13), which CUDA 12.9 accepts (CUDA 12.x rejects GCC > 14).
# python3-numpy lets CMake register the iq_parity/converter host tests (C10); python3-venv is
# available for isolated Python work. The CUDA build itself only needs the toolchain below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git pkg-config \
        g++-13 gcc-13 libstdc++-13-dev \
        cmake ninja-build zstd \
        python3 python3-numpy python3-pytest python3-regex python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Fail early if the image's default compiler is not distro GCC 13 or Python/numpy are missing.
RUN set -eux; \
    g++-13 --version | head -n 1; \
    g++ --version | head -n 1; \
    g++ --version | head -n 1 | grep -q ' 13\.'; \
    cmake --version | head -n 1; \
    ninja --version; \
    python3 --version; \
    python3 -c 'import numpy, pytest; print("numpy", numpy.__version__, "pytest", pytest.__version__)'

# Writable location for the clean-header CUDA overlay roots created at container start.
RUN mkdir -p /opt/inferrum/toolkits \
    && chown vscode:vscode /opt/inferrum/toolkits
ENV INFERRUM_TOOLKIT_OVERLAY_DIR=/opt/inferrum/toolkits
