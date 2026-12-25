# Tegel toolchain: canonical dev container

Tegel builds two release artifacts from one tree:

| profile | toolkit | target arches | artifact |
| --- | --- | --- | --- |
| `legacy` | CUDA 12.9.86 | `60-real;61-real;70-real;72-real;75-real;80-real;86-real` | Pascal through Ampere (primary sm_61/75/86) |
| `modern` | CUDA 13.0.88 | `75-real;80-real;86-real` | Turing + Ampere (no Pascal/Volta) |

**The canonical build/test toolchain is the Tegel dev container**: Ubuntu 24.04 (glibc 2.39),
distro GCC/g++-13, CMake, Ninja, Python 3 + numpy, and CUDA 12.9/13. Do **not** use the
host-extracted `$HOME/opt/gcc-13-local` compiler or host-patched CUDA headers for canonical
builds; the container scripts never reference either. (Older host-path examples still visible in
`docs/oldgpu/BUILD.md` are superseded by this document.)

## 1. Container image and layout

Fork-owned files:

- `.devcontainer/Dockerfile` — image definition (base `mcr.microsoft.com/devcontainers/base:ubuntu-24.04`).
- `.devcontainer/devcontainer.json` — VS Code / devcontainer CLI configuration (repo mounted at
  `/workspaces/tegel`, host CUDA toolkits mounted read-only, `remoteUser: vscode`,
  `postCreateCommand` runs `tools/oldgpu/setup-cuda-overlays.sh`).
- `tools/oldgpu/setup-cuda-overlays.sh` — creates clean-header CUDA toolkit overlay roots inside the
  container (see §2).
- `tools/oldgpu/build-profile.sh` — in-container configure/build/test for `legacy` or `modern`.
- `tools/oldgpu/verify-in-container.sh` — full C1 verification inside the container.
- `tools/oldgpu/container.sh` — host-side helper: image build, container start/exec, profile build,
  verification, status, teardown.

Image built and verified on 2026-12-22 (branch `oldgpu/devcontainer`, base `afc20aa58`):

| item | value |
| --- | --- |
| image | `tegel-devcontainer:ubuntu-24.04` |
| image id | `sha256:6ecedb45e118f56317624c688676ddcfcc8e5128235b8b9be592557870c7fe57` |
| image size | 1.08 GB (`1078690492` bytes); base image layer ~712 MB + apt toolchain layer 367 MB |
| container name | `tegel-devcontainer` (override with `TEGEL_DEV_CONTAINER` for parallel worktrees) |
| workspace | `/workspaces/tegel` (host repo bind mount) |
| user | `vscode` (uid/gid 1000) |
| OS / libc | Ubuntu 24.04.3 LTS, glibc 2.39 |
| C/C++ | distro `g++-13` / `gcc-13` 13.3.0 (default `/usr/bin/g++` is also GCC 13) |
| CMake / Ninja | 3.28.3 / 1.11.1 |
| Python | 3.12.3, numpy 1.26.4, pytest 7.4.4, venv, regex |
| installed extras | `build-essential ca-certificates curl git pkg-config zstd` |
| CUDA mounts | host `$HOME/opt/cuda-12.9` (9.4 GB) and `$HOME/opt/cuda-13.0` (7.1 GB) bind-mounted read-only at `/opt/cuda-12.9` and `/opt/cuda-13.0` |
| overlay roots | `/opt/tegel/toolkits/cuda-12.9-clean` (27 MB) and `cuda-13.0-clean` (30 MB) inside the container writable layer |

No `docker builder prune` was run. The host Docker build cache was already ~24.3 GB before this work
and measured 24.66 GB after the image build; root filesystem free space stayed ~14 GB.

## 2. CUDA 12.9 / 13.0 in the container: bind mounts + clean-header overlays

Copying both toolkits into image layers would add 16.5 GB to a root filesystem with ~14 GB free, so
the toolkits stay as read-only host bind mounts. Both host toolkits have `crt/math_functions.h`
patched for the host's Ubuntu 26.04 glibc 2.43 C23 declarations
([the commands](#7-the-cuda-header-patch-for-glibc-241-or-newer)):

- CUDA 12.9 `$HOME/opt/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h`
  (`$HOME/opt/cuda-12.9/include` is a symlink to `targets/x86_64-linux/include`) has
  `__THROW` added to `rsqrt`, `rsqrtf`, `sinpi`, `sinpif`, `cospi`, `cospif`; pristine backup is
  `math_functions.h.orig-inferrum` (sha256 `2f2189d1752d862e96122f985484c89e16bd03a485a01e1f114514f738a2ed4f`;
  patched file sha256 `f8f3363bbe32343ca3c2d974719e67884826db2ddc838783dd0c41c2b5f3cd8c`).
- CUDA 13.0 `$HOME/opt/cuda-13.0/targets/x86_64-linux/include/crt/math_functions.h` has
  `noexcept (true)` added to `rsqrt`, `rsqrtf`; pristine backup is `math_functions.h.orig-haru`
  (sha256 `decdc28efcfaf0aaf806abc96d7bba9cb84b37c6e83cb82cda59b6aa59916ff8`; patched file sha256
  `13256b220d400a5665cde8bc87c21b0188944390c6a945a7fffa2827254b305a`).

Ubuntu 24.04's glibc 2.39 `bits/mathcalls.h` does not declare the C23 `cospi`/`sinpi`/`rsqrt`
variants, so the host patch is not needed inside the container. `tools/oldgpu/setup-cuda-overlays.sh`
creates a lightweight overlay toolkit root for each toolkit:

- Copies only `bin/nvcc` (27–30 MB) because nvcc and CMake resolve the toolkit root from nvcc's real
  path; every other file/directory is a symlink into the read-only mount.
- Replaces `crt/math_functions.h` with a pristine header: uses an unpatched `math_functions.h.orig*`
  backup when present, otherwise an already-pristine toolkit header, otherwise strips the host's
  `__THROW`/`noexcept (true)` specifiers (verified byte-identical to the pristine backups:
  6 substitutions for CUDA 12.9, 2 for CUDA 13.0).
- Verifies `nvcc --version` and that the overlay header has no C23 exception specifier.

All canonical build commands point `CMAKE_CUDA_COMPILER` at the overlay (`/opt/tegel/toolkits/cuda-12.9-clean/bin/nvcc`
or `cuda-13.0-clean/bin/nvcc`), so no build depends on the host-patched header. Verified hashes in
the container are the pristine `2f2189…` (12.9) and `decdc2…` (13.0). A clean machine without the
`.orig-*` backups or with a clean toolkit header works through the same script.

The container does not install the Python server `.venv`; builds pass `-DBASALT_PYTHON_ENV=OFF`
(as in the scoped toolchain builds). Installed `python3-numpy` lets CMake register the
`iq_parity_fixtures`/converter host tests; `python3-venv` is available if a full environment is
needed later.

## 3. Commands

### 3.1 Host helper (recommended)

Run from the repo checkout (any checkout/worktree containing `.devcontainer/` and `tools/oldgpu/`;
the script mounts its own repo root at `/workspaces/tegel`):

```sh
cd tegel                # the checkout, or any worktree of it
tools/oldgpu/container.sh build-image
tools/oldgpu/container.sh up
tools/oldgpu/container.sh build legacy /tmp/tegel-build-legacy
tools/oldgpu/container.sh build modern /tmp/tegel-build-modern
tools/oldgpu/container.sh verify
tools/oldgpu/container.sh status
tools/oldgpu/container.sh down
```

Environment overrides: `TEGEL_DEV_IMAGE`, `TEGEL_DEV_CONTAINER` (needed if two worktrees run
containers at the same time), `CUDA_12_9_ROOT`, `CUDA_13_0_ROOT`. If a container with the chosen
name already mounts a different workspace path, `container.sh up` refuses and asks you to `down`
it or choose another name. `container.sh down` removes only the named Tegel container; it never
touches `trusting_pascal` or other containers.

### 3.2 Equivalent raw Docker commands

```sh
cd tegel

docker build -t tegel-devcontainer:ubuntu-24.04 -f .devcontainer/Dockerfile .devcontainer

docker run -d --name tegel-devcontainer --hostname tegel-devcontainer \
  --user vscode \
  -v "$PWD:/workspaces/tegel" \
  -v $HOME/opt/cuda-12.9:/opt/cuda-12.9:ro \
  -v $HOME/opt/cuda-13.0:/opt/cuda-13.0:ro \
  -w /workspaces/tegel \
  tegel-devcontainer:ubuntu-24.04 sleep infinity

docker exec -u vscode -w /workspaces/tegel tegel-devcontainer \
  bash tools/oldgpu/setup-cuda-overlays.sh

docker exec -u vscode -w /workspaces/tegel tegel-devcontainer \
  bash tools/oldgpu/build-profile.sh legacy /tmp/tegel-build-legacy

docker exec -u vscode -w /workspaces/tegel tegel-devcontainer \
  bash tools/oldgpu/build-profile.sh modern /tmp/tegel-build-modern

docker exec -u vscode -w /workspaces/tegel tegel-devcontainer \
  bash tools/oldgpu/verify-in-container.sh

docker rm -f tegel-devcontainer
```

### 3.3 Exact configure/build/test commands inside the container

Legacy (CUDA 12.9 + distro g++-13):

```sh
/usr/bin/cmake -S /workspaces/tegel -B /tmp/tegel-build-legacy -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER=/opt/tegel/toolkits/cuda-12.9-clean/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DTEGEL_PROFILE=legacy \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON

/usr/bin/cmake --build /tmp/tegel-build-legacy -j "$(nproc)" --target \
  basalt_backend_common basalt_backend_pascal basalt_backend_volta \
  basalt_backend_turing basalt_backend_ampere \
  backend_backend_caps_test backend_backend_codec_test backend_backend_ext_test \
  backend_backend_plan_test backend_backend_registry_test backend_host_gating_test \
  tegel_arch_probe

for t in backend_backend_caps_test backend_backend_codec_test backend_backend_ext_test \
         backend_backend_plan_test backend_backend_registry_test backend_host_gating_test; do
  /tmp/tegel-build-legacy/$t
done

python3 tools/backend/check_arch_coverage.py --profile legacy \
  --cuobjdump /opt/tegel/toolkits/cuda-12.9-clean/bin/cuobjdump \
  /tmp/tegel-build-legacy/tegel_arch_probe
```

Modern (CUDA 13 + distro g++-13):

```sh
/usr/bin/cmake -S /workspaces/tegel -B /tmp/tegel-build-modern -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER=/opt/tegel/toolkits/cuda-13.0-clean/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DTEGEL_PROFILE=modern \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON

/usr/bin/cmake --build /tmp/tegel-build-modern -j "$(nproc)" --target \
  basalt_backend_common basalt_backend_turing basalt_backend_ampere \
  backend_backend_caps_test backend_backend_codec_test backend_backend_ext_test \
  backend_backend_plan_test backend_backend_registry_test backend_host_gating_test \
  tegel_arch_probe

for t in backend_backend_caps_test backend_backend_codec_test backend_backend_ext_test \
         backend_backend_plan_test backend_backend_registry_test backend_host_gating_test; do
  /tmp/tegel-build-modern/$t
done

python3 tools/backend/check_arch_coverage.py --profile modern \
  --cuobjdump /opt/tegel/toolkits/cuda-13.0-clean/bin/cuobjdump \
  /tmp/tegel-build-modern/tegel_arch_probe
```

`tools/oldgpu/build-profile.sh <legacy|modern> [build-dir]` runs exactly these steps, and
`tools/oldgpu/verify-in-container.sh` runs the version/overlay checks plus both profiles from fresh
temporary build directories. `-DTEGEL_PROFILE=auto` also selects these profiles automatically
from the CUDA version (CUDA 12.9 -> legacy, CUDA 13 -> modern). `-DTEGEL_PROFILE=upstream` is
only for upstream Blackwell donor builds.

## 4. Verification evidence (inside the container, 2026-12-22)

Run via `tools/oldgpu/container.sh verify` (container `tegel-devcontainer`, image
`tegel-devcontainer:ubuntu-24.04`, 1m17s wall):

- Versions: Ubuntu 24.04.3 LTS, glibc 2.39, `g++-13`/`g++` 13.3.0, cmake 3.28.3, ninja 1.11.1,
  python3 3.12.3, numpy 1.26.4.
- Clean headers: CUDA 12.9 clean overlay sha256 `2f2189d1…a2ed4f`, CUDA 13.0 clean overlay sha256
  `decdc28e…916ff8` (both match the pristine headers; both toolkit overlays compile `.cu` sources on
  Ubuntu 24.04 without the host glibc-C23 patch).
- Legacy configure: `-- tegel: profile legacy, CUDA 12.9.86, CUDA arch
  60-real;61-real;70-real;72-real;75-real;80-real;86-real`; `basalt_backend_common`,
  `basalt_backend_pascal`, `basalt_backend_volta`, `basalt_backend_turing`,
  `basalt_backend_ampere`, all six backend host test executables and `tegel_arch_probe` built.
- Modern configure: `-- tegel: profile modern, CUDA 13.0.88, CUDA arch 75-real;80-real;86-real`;
  `basalt_backend_common`, `basalt_backend_turing`, `basalt_backend_ampere`, all six backend host
  tests and `tegel_arch_probe` built.
- Host tests: `backend_backend_caps_test`, `backend_backend_codec_test`,
  `backend_backend_ext_test`, `backend_backend_plan_test`, `backend_backend_registry_test`,
  `backend_host_gating_test` all exit 0 in both profiles (`host_gating_test: ok`); build is
  `-Werror`-clean with the repo warnings target.
- Arch coverage: `check_arch_coverage.py` reports legacy ELF `sm_60,sm_61,sm_70,sm_72,sm_75,sm_80,sm_86`
  (`OK (legacy)`) and modern ELF `sm_75,sm_80,sm_86` (`OK (modern)`), no forbidden Ada/Blackwell
  archs and no PTX (real-only cubins).
- On that date the full `basalt` binary did not link yet. It does now, in both profiles:
  [BUILD.md](BUILD.md#old-gpu-full-build-wave-3-agent-buildfix).

## 5. GPU passthrough in Docker: status and safe alternative

**Blocked at the host Docker/CDI layer without host root changes (verified 2026-12-22):**

- Docker Engine 29.10.1 server; `docker run --gpus all ...` fails with:
  `docker: Error response from daemon: failed to discover GPU vendor from CDI: no known GPU vendor found`.
- `docker run --device nvidia.com/gpu=all ...` fails with
  `CDI device injection failed: unresolvable CDI devices nvidia.com/gpu=all`; `--runtime=nvidia`
  fails with `unknown or invalid runtime name: nvidia`.
- The NVIDIA container toolkit is not installed on the host: no `nvidia-ctk`,
  `nvidia-container-runtime`, or `nvidia-container-cli`; `/etc/cdi` and `/var/run/cdi` do not exist
  (`docker info` lists CDI spec dirs `/etc/cdi` and `/var/run/cdi`); `/etc/docker/daemon.json` does
  not exist. Without root, the NVIDIA CDI spec/runtime
  registration cannot be installed and the daemon cannot be reconfigured without a host admin
  action. Do not add `--gpus all` to `devcontainer.json` `runArgs` on this host; container CPU
  builds/tests do not need a GPU.
- Proper host fix when someone has root: install `nvidia-container-toolkit`, then either
  `sudo nvidia-ctk runtime configure --runtime=docker` or
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, and restart Docker; verify with
  `docker run --rm --gpus all tegel-devcontainer:ubuntu-24.04 nvidia-smi -L`.

**Safe container-side alternative (no host changes; verified with `nvidia-smi`, no GPU compute):**

Mount the six `/dev/nvidia*` device nodes and the host driver libraries explicitly:

```sh
docker run --rm \
  --device /dev/nvidiactl --device /dev/nvidia0 --device /dev/nvidia1 \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools --device /dev/nvidia-modeset \
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.620.73.04:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.620.73.04:ro \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.620.73.04:/usr/lib/x86_64-linux-gnu/libcuda.so.620.73.04:ro \
  tegel-devcontainer:ubuntu-24.04 \
  nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```

Measured output: `NVIDIA GeForce RTX 3070, 8.6` and `NVIDIA GeForce RTX 2070 SUPER, 7.5`. A CUDA
application inside the container would additionally need the driver's JIT compiler library
(`libnvidia-ptxjitcompiler.so.*`) and any other driver libs it loads; that runtime path was not
exercised. Until CDI is configured on the host, GPU parity and benchmark runs stay host-side, or use the
explicit `--device`/driver-lib mounts above.

## 6. Host-only notes (superseded)

The previous no-sudo host bootstrap (`$HOME/opt/gcc-13-local` extracted from Ubuntu `.deb`s,
and `cmake/oldgpu.cmake`'s configure-time check for the host-patched CUDA `math_functions.h`) is no
longer the canonical build path and is not used by `.devcontainer/` or `tools/oldgpu/`. The
configure-time check in `cmake/oldgpu.cmake` remains as a guard for host builds on glibc >= 2.41;
inside Ubuntu 24.04 it is satisfied without patching because the container's clean-header overlay is
used and glibc 2.39 lacks the conflicting declarations. `tools/backend/check_arch_coverage.py`
accepts `--cuobjdump` explicitly (or `CUOBJDUMP`); use the matching toolkit's `cuobjdump` as shown
above.

## 7. The CUDA header patch for glibc 2.41 or newer

glibc 2.41 (Ubuntu 25.04) declares `sinpi` and `cospi`, and glibc 2.42 `rsqrt` too, all with `noexcept`. CUDA's
own declarations of them conflict when they lack it: CUDA 12.9 lacks it on all three, CUDA 13.0 on `rsqrt` only.
Ubuntu 24.04 needs no patch.

The file is `targets/x86_64-linux/include/crt/math_functions.h` in the toolkit's folder. Put your toolkit's path in,
and leave `sudo` out if the toolkit is yours. For CUDA 12.9:

```sh
sudo sed -i.orig -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ +(double|float) +(rsqrt|sinpi|cospi)f?\((double|float) x\));/\1 __THROW;/' \
    /usr/local/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h
```

For CUDA 13.0:

```sh
sudo sed -i.orig -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ +(double|float) +rsqrtf?\((double|float) x\));/\1 noexcept (true);/' \
    /usr/local/cuda-13.0/targets/x86_64-linux/include/crt/math_functions.h
```

A declaration before and after, in CUDA 12.9:

```
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x) __THROW;
```

Run the command once. It keeps the header as it was in `math_functions.h.orig`, and a second run would overwrite that
copy. `diff math_functions.h.orig math_functions.h` then shows six changed lines for 12.9 and two for 13.0. Checked
with CUDA 12.9.86 and 13.0.88: the result is the patched header of section 2, byte for byte.

With CUDA 12.9 the configure stops with a message when the patch is missing. With CUDA 13.0 it does not check.
