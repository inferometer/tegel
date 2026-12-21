# Inferrum toolchain setup (Linux x64, no sudo)

Inferrum (the Basalt fork) builds two release artifacts from one tree (DECISIONS.md D8/D9):

| profile | toolkit | target arches | artifact |
| --- | --- | --- | --- |
| `legacy` | CUDA 12.9.x | `60-real;61-real;70-real;72-real;75-real;80-real;86-real` | Pascal through Ampere (primary sm_61/75/86) |
| `modern` | CUDA 13.x | `75-real;80-real;86-real` | Turing + Ampere (no Pascal/Volta) |

On this machine the CUDA toolkits live at `/home/shogo/opt/cuda-12.9` (12.9.86) and
`/home/shogo/opt/cuda-13.0` (13.0.88). **Use `/usr/bin/cmake`** (4.2.3; and `/usr/bin/ctest` for
tests): the `cmake`/`ctest` first on `PATH` (`~/.local/bin/...`) are broken Python wrappers.
`ninja` and `make` are at `/usr/bin`.

`cmake/oldgpu.cmake` validates the selected profile against `nvcc --list-gpu-arch` /
`--list-gpu-code`, rejects sm_89/90/100/103/110/120/121 in old-GPU profiles, rejects CUDA 12.x
with GCC > 14, and checks the CUDA 12.x/glibc math header pair before compilation. Configure with
`-DINFERRUM_PROFILE=upstream` for an upstream single-CC (120/121) donor build.

## 1. Local g++-13 without sudo (needed by CUDA 12.9)

CUDA 12.9's `crt/host_config.h` rejects GCC > 14; the host has `g++` 15.2 and `gcc-13` (C only:
no `g++-13`/`cc1plus`). `gcc-13`, `gcc-13-x86-64-linux-gnu` and `libstdc++-13-dev` are already
installed; only the C++ front end (`cc1plus`) and driver are missing. They are extracted from the
Ubuntu `g++-13` packages into `/home/shogo/opt/gcc-13-local` and the extracted driver is made
relocatable by symlinking the installed gcc-13 runtime/headers into the same prefix:

```sh
mkdir -p /tmp/opencode/debs-gxx13
cd /tmp/opencode/debs-gxx13
apt-get download g++-13-x86-64-linux-gnu g++-13

mkdir -p /home/shogo/opt/gcc-13-local
cd /home/shogo/opt/gcc-13-local
dpkg-deb -x /tmp/opencode/debs-gxx13/g++-13-x86-64-linux-gnu_13.4.0-10ubuntu1.1_amd64.deb .
dpkg-deb -x /tmp/opencode/debs-gxx13/g++-13_13.4.0-10ubuntu1.1_amd64.deb .

# complete the prefix from the already installed gcc-13 / libstdc++-13-dev
mkdir -p usr/lib/gcc/x86_64-linux-gnu usr/include/c++ usr/include/x86_64-linux-gnu/c++ \
         usr/libexec/gcc/x86_64-linux-gnu/13 bin
ln -sfn /usr/lib/gcc/x86_64-linux-gnu/13 usr/lib/gcc/x86_64-linux-gnu/13
ln -sfn /usr/include/c++/13 usr/include/c++/13
ln -sfn /usr/include/x86_64-linux-gnu/c++/13 usr/include/x86_64-linux-gnu/c++/13
for f in cc1 collect2 liblto_plugin.so lto-wrapper lto1; do
  ln -sfn "/usr/libexec/gcc/x86_64-linux-gnu/13/$f" "usr/libexec/gcc/x86_64-linux-gnu/13/$f"
done

cat > bin/g++-13 <<'EOF'
#!/bin/sh
exec /home/shogo/opt/gcc-13-local/usr/bin/x86_64-linux-gnu-g++-13 "$@"
EOF
cat > bin/gcc-13 <<'EOF'
#!/bin/sh
exec /usr/bin/x86_64-linux-gnu-gcc-13 "$@"
EOF
chmod +x bin/g++-13 bin/gcc-13
```

Verify (expect `13.4.0` and a runnable binary):

```sh
/home/shogo/opt/gcc-13-local/bin/g++-13 --version | head -1
printf '#include <iostream>\nint main(){std::cout<<"ok\\n";}\n' >/tmp/opencode/gxx13_test.cpp
/home/shogo/opt/gcc-13-local/bin/g++-13 -std=c++20 /tmp/opencode/gxx13_test.cpp -o /tmp/opencode/gxx13_test
/tmp/opencode/gxx13_test
```

The extracted `usr/libexec/.../cc1plus` is the only binary from the `.deb`; all headers/libraries
come from the system packages. `apt-get download` needs no root. (A fresh machine that lacks
`gcc-13`/`libstdc++-13-dev` also needs those `.deb`s extracted with the same prefix.)

## 2. CUDA 12.9 + glibc 2.41+ math header conflict

On Ubuntu 26.04 (glibc 2.43), `<bits/mathcalls.h>` declares C23 `cospi`, `sinpi`, `rsqrt` (and
`f` variants) with `__THROW` (= `noexcept(true)` in C++), enabled because `g++` predefines
`_GNU_SOURCE`. CUDA 12.9's `crt/math_functions.h` declares the same six functions without
`__THROW`, so `nvcc` fails with `exception specification is incompatible with that of previous
function "cospi"` on every `.cu` file. CUDA 13 fixed this by adding the same exception specifier
(`__NV_IEC_60559_FUNCS_EXCEPTION_SPECIFIER` / `noexcept (true)`). The local CUDA 12.9 header had
the equivalent 6-line fix applied and the original is kept beside it:

```sh
H=/home/shogo/opt/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h
cp --update=none "$H" "$H.orig-inferrum"
python3 - "$H" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
for n in ("rsqrt", "rsqrtf", "sinpi", "sinpif", "cospi", "cospif"):
    pat = re.compile(r"(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float)\s+"
                     + n + r"\((?:double|float) x\));")
    s, k = pat.subn(r"\1 __THROW;", s)
    if k != 1:
        raise SystemExit(f"{n}: substitutions {k}")
open(p, "w").write(s)
PY
```

The resulting declarations are e.g.
`extern ... float rsqrtf(float x) __THROW;` (same for `cospi`, `sinpi` and `f` variants).
Restore the original with `cp "$H.orig-inferrum" "$H"` if needed. `cmake/oldgpu.cmake` checks
for this conflict at configure time and prints this instruction instead of letting `nvcc` fail
with a parser error. Machines with older glibc or CUDA 13 do not need the patch.

Verify the multi-arch compiler works without touching the GPU:

```sh
GXX=/home/shogo/opt/gcc-13-local/bin/g++-13
cat >/tmp/opencode/hello.cu <<'EOF'
#include <cuda_runtime.h>
#include <cstdio>
__global__ void k(float* p){ p[threadIdx.x] = 1.0f; }
int main(){ float* d = nullptr; cudaMalloc(&d, 4); k<<<1,1>>>(d); cudaFree(d); std::printf("ok\n"); }
EOF
/home/shogo/opt/cuda-12.9/bin/nvcc -ccbin "$GXX" -std=c++20 \
  --generate-code=arch=compute_60,code=sm_60 \
  --generate-code=arch=compute_61,code=sm_61 \
  --generate-code=arch=compute_70,code=sm_70 \
  --generate-code=arch=compute_72,code=sm_72 \
  --generate-code=arch=compute_75,code=sm_75 \
  --generate-code=arch=compute_80,code=sm_80 \
  --generate-code=arch=compute_86,code=sm_86 \
  /tmp/opencode/hello.cu -o /tmp/opencode/hello_multi
/home/shogo/opt/cuda-12.9/bin/cuobjdump --list-elf /tmp/opencode/hello_multi
```

(The first command prints nvcc's deprecation warning for pre-sm_75 offline compilation; it is
harmless.)

## 3. Tool summary

- `/usr/bin/cmake` 4.2.3
- `/opt/cuda-12.9` = `/home/shogo/opt/cuda-12.9/bin/nvcc` 12.9.86 (sm_50..121; patched
  `crt/math_functions.h` as above)
- `/opt/cuda-13.0` = `/home/shogo/opt/cuda-13.0/bin/nvcc` 13.0.88 (sm_75..121; no sm_60/61/70/72)
- host C++ compiler for CUDA 12.9: `/home/shogo/opt/gcc-13-local/bin/g++-13` (GCC 13.4.0);
  CUDA 13 accepts the system `g++` 15.2 (also verified with local g++-13).
- `cuobjdump`: `/home/shogo/opt/cuda-12.9/bin/cuobjdump` or
  `/home/shogo/opt/cuda-13.0/bin/cuobjdump` matching the toolkit that built the artifact.
