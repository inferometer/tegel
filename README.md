# Tegel

Tegel is a fork of [Basalt](https://github.com/jesdga95/basalt) for older NVIDIA cards: GTX 10, GTX 16, RTX 20 and RTX 30 (Pascal,
Turing and Ampere, sm_61, sm_75, sm_80 and sm_86), on Linux x86-64. A mixture-of-experts model runs with one card of 8 GB, Qwen4 also
with 6 GB: the card holds the dense weights, the context and as many experts as fit, system RAM holds the other experts, and the CPU
computes with them. A second card can take part of the work. The branch is `oldgpu/main`.

What follows down to [Basalt](#basalt) is for these cards. The rest of the page is Basalt's own README: its releases, its NVFP4 packs
and its requirements are for Blackwell cards and do not apply here.

| | Runs on old cards |
|---|---|
| Tuned | Qwen4-35B-A3B, [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md#on-gtx-10-rtx-20-and-rtx-30-cards), [NemoChonk Nano](docs/models/mistral5.md#on-rtx-20-and-rtx-30-cards) (`mistral5`; run on an RTX 2080 Ti and on an RTX 3070 with an RTX 2070 SUPER, not yet on a GTX 10) |
| Runs, less tuned | [Qwen3.8-27B](docs/oldgpu/QWEN38_27B.md), [Inkling 2 Mini](docs/oldgpu/INKLING2.md), [Muse Glimmer 1.5](docs/models/museglimmer.md), [Nemotron Cascade 3](docs/models/nemotron-cascade3.md); each page says what has been tested |
| Not yet | the other models, images and video |

Which quantization types to use for each: [tensor types on old GPUs](docs/oldgpu/TENSOR_TYPES.md). Volta (sm_70, sm_72) compiles but
has never run on a card.

### Speed

Tokens per second for one conversation, the prompt read cold, then 128 tokens written. Mean of two runs.

| Card | Model | Prompt tokens | Reading | Writing | Commit |
|---|---|---|---|---|---|
| GTX 1080 8 GB (180 W, PCIe 3.0 x8), Ryzen 5 2600 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 825 | 48.2 | 5d60ae043 |
| the same | the same | 15,999 | 791 | 46.7 | 5d60ae043 |
| the same, `--max-context 131072` | the same | 2,047 | 771 | 48.0 | 5d60ae043 |
| GTX 1080 Ti 11 GB (250 W, PCIe 3.0 x16), Core i5-8500 | the same | 2,047 | 1,032 | 52.8 | c27596a3f |
| the same | the same | 15,999 | 887 | 51.0 | c27596a3f |
| the same | the same | 1,911 | 982 | 55.4 | 9e15374ac |
| the same | the same | 59,999 | 543 | 45.1 | d7e754749 |
| the same | Qwen3.8-27B UD-Q3_K_XL | 1,983 | 299 | 5.2 | d7e754749 |
| the same | Nemotron Cascade 3 Q4_0, experts Q8_0 | 1,988 | 1,039 | 48.5 | d7e754749 |
| the same | Inkling 2 Mini IQ4_NL | 1,984 | 363 | 28.3 | d7e754749 |
| Tesla P100 16 GB (300 W, PCIe 3.0 x16), 2x Xeon Gold 6134 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 446 | 56.9 | 2ee63efab |
| the same | the same | 15,999 | 469 | 54.6 | 2ee63efab |
| GTX 1660 SUPER 6 GB (130 W, PCIe 3.0 x16), Xeon E5-2673 v4 | the same | 2,047 | 627 | 49.7 | b1aa53c65 |
| the same | the same | 15,999 | 625 | 49.7 | b1aa53c65 |
| the same | Qwen4-35B-A3B UD-IQ1_S | 2,047 | 590 | 58.2 | b1aa53c65 |
| the same | the same | 15,999 | 581 | 57.3 | b1aa53c65 |
| RTX 2080 Ti 11 GB (300 W, PCIe 3.0 x16), Xeon E5-2686 v4 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 1,917 | 99.5 | af62b3183 |
| the same | the same | 15,999 | 2,157 | 97.9 | af62b3183 |
| RTX 3060 12 GB (120 W, PCIe 3.0 x16), 2x Xeon E5-2673 v4 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 1,234 | 53.8 | 6ee00e193 |
| the same | the same | 15,999 | 1,383 | 50.8 | 6ee00e193 |
| Two RTX 3060 12 GB (120 W, PCIe 3.0 x16 each) | the same | 2,047 | 1,427 | 73.4 | 6ee00e193 |
| the same | the same | 15,999 | 2,166 | 72.5 | 6ee00e193 |
| RTX 2070 SUPER 8 GB (215 W, PCIe 3.0 x8), Ryzen 5 3600XT | the same | 1,911 | 842 | 72.6 | 9e15374ac |
| RTX 3070 8 GB (220 W, PCIe 4.0 x8), the same PC | the same | 1,911 | 1,607 | 82.1 | 9e15374ac |
| RTX 3070 with the RTX 2070 SUPER | the same | 1,911 | 1,464 | 95.7 | 9e15374ac |
| RTX 3070 8 GB (220 W, PCIe 4.0 x8), Ryzen 5 3600XT | Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS | 1,999 | 497 | 33.2 | b99933a3a |
| RTX 3070 with an RTX 2070 SUPER 8 GB (215 W, PCIe 3.0 x8) | the same | 1,999 | 451 | 39.4 | b99933a3a |

K/V in FP16. Qwen4: context 17,000 where the row names no other, the pack made by the steps below; the GTX 1080 wrote 256 tokens; the GTX 1660 SUPER ran in a container with 19.2 CPUs, the
Tesla P100 in one with 7.7, the RTX 2080 Ti in one with 34.5; the latter wrote a whole answer of 460 tokens and 600 tokens of a longer one. Flash-Next: context 8,192, 256 tokens written, 48 GB of free RAM. Its prompts are the first after a start,
which also loads code onto the cards, and single reads came out 17 to 24 % slower than the others: the RTX 3070 read at 441 and at
553 tok/s.

The GTX 1080 Ti ran in a container with 5.76 CPUs. Its prompt of 59,999 tokens had a context of 65,536; 543 is one run, the writing the mean
of two, and a third run wrote at 31.7 for a reason not found. The other three models ran through the server with a context of 8,192, the
first prompt right after the start and a short chat. Qwen3.8-27B drafted; the CPU computed 25 of its 64 MLPs.

Qwen4 looks up parts of its n-gram table for every token, and a text the PC has not read before takes them from the drive. From a SATA SSD
the GTX 1080 Ti read such a text at 587 tok/s with 2,047 tokens, 580 with 15,999 and 454 with 59,999 (d7e754749); its rows
in the table are for texts whose parts were in RAM.

The rows with 1,911 prompt tokens: through the server with a context of 32,768, 600 tokens written; on the GTX 1080 Ti the mean of four
runs. In the PC with the RTX 3070 and the RTX 2070 SUPER, other programs used 1 to 2.3 of the 12 CPU threads during these runs.

The single RTX 3060 read the 2,047 tokens at 1,104 and at 1,364 tok/s. The runs on the RTX 3060 used 20 threads of the Xeons.

### From a clone to a chat

You need:

- Linux x86-64, a CPU with AVX2, an NVIDIA card of the table below. Windows is not supported for these cards, and WSL2 has not been
  tried with them.
- 32 GB of RAM for the pack of this example. With 24 GB (21.5 GiB free) it wrote about 12 % slower, and with 16 GB (14 GiB free) the
  start was refused, both with an 8 GB card imitated on a larger one (6ee00e193).
- With 16 GB of RAM take the smaller and less accurate UD-IQ1_S: put its name in place of UD-IQ4_XS in the steps below (44 GB of disk).
  On a GTX 1660 SUPER with 6 GB it wrote at 54 tok/s with 14 GiB of RAM free, as with 60, at 52 with 10 GiB and at 48 with 8 GiB, where
  the first prompt of 5,500 tokens took 26 s instead of 10 (two NVMe drives as one; b1aa53c65). The
  converter itself needs 1.2 GiB.
- 70 GB of free disk: 32 GB of downloads and the pack made from them.
- Ninja, Git, and CMake 3.30 or newer. Ubuntu 24.04 has CMake 3.28, which stops at the presets with `Unrecognized "version" field`.
  With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, `uv tool install cmake` gets a current one.
- The toolkit and compiler of your card. NVIDIA's packages `cuda-toolkit-13-0` and `cuda-toolkit-12-9`
  ([archive](https://developer.nvidia.com/cuda-toolkit-archive)) install into `/usr/local`:

| Card | Driver | CUDA toolkit | Compiler |
|---|---|---|---|
| RTX 20, RTX 30, GTX 16 | 580 or newer | 13.0 or newer | GCC 13 or newer |
| GTX 10, Tesla P100 | 535 or newer | 12.9 (CUDA 13 cannot compile for them) | GCC 13 or 14 |

GTX 16 cards build like RTX 20, not like GTX 10. They have no tensor cores and read prompts as a GTX 10 does
([tensor types](docs/oldgpu/TENSOR_TYPES.md#kernels-any-model-can-call)). Of all cards with less than 8 GB, only the GTX 1660 SUPER
above has run a model so far.

On Ubuntu 25.04 and newer (glibc 2.41 on), one header of CUDA 12.9 and 13.0 needs a small patch before the build:
[the command](docs/oldgpu/TOOLCHAIN.md#7-the-cuda-header-patch-for-glibc-241-or-newer). Ubuntu 24.04 does not need it.

**1. Build.** For RTX 20, RTX 30 and GTX 16, with the toolkit in `/usr/local/cuda` or its `nvcc` on the `PATH`:

```sh
git clone -b oldgpu/main https://github.com/inferometer/tegel
cd tegel
cmake --preset release -DBASALT_MODELS="qwen4exp;mistral5"      # leave the option out for every model
cmake --build --preset release                                  # bin/basalt, and .venv with the server's Python packages
```

For GTX 10 the first `cmake` line names the older toolkit and its compiler:

```sh
cmake --preset release -DBASALT_MODELS="qwen4exp;mistral5" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
    -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CUDA_ARCHITECTURES=61-real
```

`61-real` builds for GTX 10 alone. With an RTX card beside it, add that card's: `"61-real;75-real"` for RTX 20, `"61-real;86-real"` for RTX
30. A Tesla P100 takes `60-real` in place of `61-real`.

The configure chooses the cards by the toolkit and says so (`tegel: profile modern`, or `legacy` for GTX 10). `bin/basalt doctor` then
checks the driver, the card, cuBLAS and the Python packages.

**2. Get a model.** There are no ready packs for old cards. Download a GGUF and convert it, here Unsloth's Qwen4-35B-A3B in IQ4_XS
(32 GB in two files; name the first one):

```sh
uv tool run --from huggingface-hub hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --compat-bf16 --no-vision --name Qwen4-35B-A3B --out models/Qwen4-35B-A3B-UD-IQ4_XS.basalt
```

The GGUF files can go afterwards. If the build fetched `uv` itself, use the path the configure printed after `made by`.

The example leaves out the model's draft layer, so on one card it drafts only where the reply repeats text of the conversation, and on
two cards not at all. On old cards that layer is a [pack of its own](docs/models/qwen4-35b-a3b.md#drafting).

The page of each other model in the first table has its own download and convert commands.

**3. Start the server.** Save this as `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-UD-IQ4_XS.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

**4. Chat.** When the terminal says `loaded`, open <http://127.0.0.1:8080> and press Chat, or point an OpenAI-compatible client at
`http://127.0.0.1:8080/v1` with the model `qwen4`.

A longer context, a second card and every other setting: [configuration](docs/configuration/index.md) and
[multi-GPU](docs/configuration/gpus.md). For developers: [the old-GPU build](docs/oldgpu/BUILD.md) and
[its container](docs/oldgpu/TOOLCHAIN.md).

# Basalt

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

Use a **v0.8.0 or newer** prebuilt archive for the commands below. Replace `X.Y.Z` and the platform with the
folder name you unpacked. Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.
If uv cannot find `pyproject.toml`, check whether you are inside `bin/` or one level above the extracted folder.

The v0.7.3 archive ships `requirements.txt`. Follow the [v0.7.3 instructions](https://github.com/jesdga95/basalt/blob/v0.7.3/README.md#quick-start)
for that release or extract the newer archive into a fresh folder. Copying individual files from main mixes versions.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # every model: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Optional, to build only some models:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. A build of
some models only, the tests, or a generator of your own: [building](docs/building.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

This example uses one Blackwell card. From the Basalt folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [Cascade-3-30B-A3B](docs/models/nemotron-cascade3.md) | 1M | none | no | convert from GGUF ([model file](docs/model-file/nemotron-h.md)) | not measured |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs use Hadamard-rotated trellis coding with mixed-bitrate allocation (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints (measured weights, sizes, and BF16 KLD comparisons in [precision](docs/precision/index.md)): per-expert (`v8`) for [DeepSeek-V4.1-Flash](docs/precision/deepseek41.md#1214-stq-packs) (`1214` 1.75 to 3.25 bpw and `1017`; single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`) and [Qwen4-35B-A3B](docs/precision/qwen4-35b-a3b.md#stq-packs) (`v3` 2.00 to 4.00 bpw for 6 to 24 GB single GPUs), and dense per-projection (`PAIR1`) for [Muse Glimmer 1.5](docs/precision/museglimmer.md#stq-packs) (2.00 to 3.50 bpw MLP / 2.50 to 4.00 bpw attention for 12 to 24 GB single GPUs and multi-GPU `--gpu-mode split`), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
