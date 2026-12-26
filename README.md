# Tegel

<p align="center"><img src="assets/tegel-mark.svg" alt="Tegel" width="160"></p>

Tegel is a fork of [Basalt](https://github.com/jesdga95/basalt) for older NVIDIA cards: GTX 10, GTX 16, RTX 20 and RTX 30 (Pascal,
Turing and Ampere, sm_61, sm_75, sm_80 and sm_86). A mixture-of-experts model runs with one card of 8 GB, Qwen4 also
with 6 GB: the card holds the dense weights, the context and as many experts as fit, system RAM holds the other experts, and the CPU
computes with them. A second card can take part of the work.

### Models on old cards

**Tuned**: most of the work went into these. They have kernels made for these cards, and their speed was measured again with each change.

| Model | Cards | Good to know |
|---|---|---|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | all, also two together | The best tested one, and the one to start with |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md#on-gtx-10-rtx-20-and-rtx-30-cards) | measured on RTX 20 and RTX 30, alone and together | Its experts take 40 GiB, most of it in RAM |
| [NemoChonk Nano](docs/models/mistral5.md#on-rtx-20-and-rtx-30-cards) (`mistral5`) | RTX 20 and RTX 30, alone and together; never run on a GTX 10 | 64 GB of RAM is the size to have |
| [Nemotron Cascade 3](docs/models/nemotron-cascade3.md) | GTX 10, RTX 20 and RTX 30; two RTX cards together | Fast at reading long prompts. One conversation at a time |

**Less tuned**: they run and their output was checked, but expect less speed.

| Model | Cards | Good to know |
|---|---|---|
| [Inkling 2 Mini](docs/oldgpu/INKLING2.md) | GTX 10, RTX 20 and RTX 30; two RTX cards together | Two cards write about a quarter faster than one. Prompts over 8,200 tokens are hardly tested |
| [Qwen3.8-27B](docs/oldgpu/QWEN38_27B.md) | GTX 10, RTX 20 and RTX 30 | Not a mixture of experts, so it should fit in VRAM: two 8 GB cards wrote 21 tok/s, 34 with drafting; one wrote 5 to 8 |
| [Muse Glimmer 1.5](docs/models/museglimmer.md#cards-without-fp4-tensor-cores) | GTX 10, RTX 20 and RTX 30 | The same: two 8 GB cards wrote 21 tok/s, 37 with drafting on code; one wrote 4 to 8 |

**Not yet**: the other models, images and video. GTX 16 cards have run Qwen4 and small Qwen3.5 models only.

Which quantization types to use for each: [tensor types on old GPUs](docs/oldgpu/TENSOR_TYPES.md). Volta (sm_70, sm_72) compiles but
has never run on a card.

## Quickstart

### What you need

- Linux x86-64 (Ubuntu 22.04, Debian 12, Fedora 36 or newer), a CPU with AVX2, and an NVIDIA card with this driver: 580 or newer for GTX
  16, RTX 20 and RTX 30, 535 or newer for GTX 10. Windows is experimental: the program is built for it, but nobody has run a model with
  it on a card yet. WSL2 has not been tried.
- 32 GB of RAM for the pack of this example. With 24 GB (21.5 GiB free) it wrote about 12 % slower, and with 16 GB (14 GiB free) the
  start was refused, both with an 8 GB card imitated on a larger one (6ee00e193).
- With 16 GB of RAM take the smaller and less accurate UD-IQ1_S: put its name in place of UD-IQ4_XS in the steps below (44 GB of disk).
  On a GTX 1660 SUPER with 6 GB it wrote at 54 tok/s with 14 GiB of RAM free, as with 60, at 52 with 10 GiB and at 48 with 8 GiB, where
  the first prompt of 5,500 tokens took 26 s instead of 10 (two NVMe drives as one; b1aa53c65). The
  converter itself needs 1.2 GiB.
- 70 GB of free disk: 32 GB of downloads and the pack made from them.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which gets Python and the server's packages.

### 1. Get Tegel

Download the archive for your card from the [releases](https://github.com/inferometer/tegel/releases): `gtx16-rtx20-rtx30` or `gtx10`, for
Linux or Windows. Unpack it, and in its folder:

```sh
uv sync                 # the server's Python packages, into .venv
bin/tegel doctor        # checks the driver, the card and the packages
```

[The install page](docs/install.md) has the details, also for Windows. To compile Tegel yourself, or for a GTX 10 beside an RTX card, see
[build from source](#build-from-source).

### 2. Get a model

There are no ready packs for old cards. Download a GGUF and convert it, here Unsloth's Qwen4-35B-A3B in IQ4_XS
(32 GB in two files; name the first one):

```sh
uv tool run --from huggingface-hub hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --compat-bf16 --no-vision --name Qwen4-35B-A3B --out models/Qwen4-35B-A3B-UD-IQ4_XS.basalt
```

The GGUF files can go afterwards.

The example leaves out the model's draft layer, so it drafts only where the reply repeats text of the conversation. On old
cards that layer is a [pack of its own](docs/models/qwen4-35b-a3b.md#drafting).

The page of each other model in the tables above has its own download and convert commands.

### 3. Start the server

Save this as `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-UD-IQ4_XS.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/tegel serve --config basalt_config.json
```

### 4. Chat

When the terminal says `loaded`, open <http://127.0.0.1:8080> and press Chat, or point an OpenAI-compatible client at
`http://127.0.0.1:8080/v1` with the model `qwen4`.

A longer context, a second card and every other setting: [configuration](docs/configuration/index.md) and
[multi-GPU](docs/configuration/gpus.md). For developers: [the old-GPU build](docs/oldgpu/BUILD.md) and
[its container](docs/oldgpu/TOOLCHAIN.md).

## Build from source

This takes the place of step 1 above. It needs:

- Ninja, Git, and CMake 3.30 or newer. Ubuntu 24.04 has CMake 3.28, which stops at the presets with `Unrecognized "version" field`.
  `uv tool install cmake` gets a current one.
- The toolkit and compiler of your card. NVIDIA's packages `cuda-toolkit-13-0` and `cuda-toolkit-12-9`
  ([archive](https://developer.nvidia.com/cuda-toolkit-archive)) install into `/usr/local`:

| Card | Driver | CUDA toolkit | Compiler |
|---|---|---|---|
| RTX 20, RTX 30, GTX 16 | 580 or newer | 13.0 or newer | GCC 13 or newer |
| GTX 10, Tesla P100 | 535 or newer | 12.9 (CUDA 13 cannot compile for them) | GCC 13 or 14 |

GTX 16 cards build like RTX 20, not like GTX 10. They have no tensor cores and read prompts as a GTX 10 does
([tensor types](docs/oldgpu/TENSOR_TYPES.md#kernels-any-model-can-call)). Of all cards with less than 8 GB, only the GTX 1660 SUPER
has run a model so far.

On Ubuntu 25.04 and newer (glibc 2.41 on), one header of CUDA 12.9 and 13.0 needs a small patch before the build:
[the command](docs/oldgpu/TOOLCHAIN.md#7-the-cuda-header-patch-for-glibc-241-or-newer). Ubuntu 24.04 does not need it.

For RTX 20, RTX 30 and GTX 16, with the toolkit in `/usr/local/cuda` or its `nvcc` on the `PATH`:

```sh
git clone https://github.com/inferometer/tegel
cd tegel
cmake --preset release -DBASALT_MODELS="qwen4exp;mistral5"      # leave the option out for every model
cmake --build --preset release                                  # bin/tegel, and .venv with the server's Python packages
```

For GTX 10 the first `cmake` line names the older toolkit and its compiler:

```sh
cmake --preset release -DBASALT_MODELS="qwen4exp;mistral5" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
    -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CUDA_ARCHITECTURES=61-real
```

`61-real` builds for GTX 10 alone. With an RTX card beside it, add that card's: `"61-real;75-real"` for RTX 20, `"61-real;86-real"` for RTX
30. A Tesla P100 takes `60-real` in place of `61-real`.

The configure chooses the cards by the toolkit and says so (`tegel: profile modern`, or `legacy` for GTX 10). `bin/tegel doctor` then
checks the driver, the card, cuBLAS and the Python packages.

## Speed

One conversation, each prompt read cold. The links show every setting, all prompt lengths, and the answers to 328 test questions.

| Cards | Model | Reading, 17K prompt | Writing after it | Drafting | Run |
|---|---|---|---|---|---|
| RTX 3070 8 GB + RTX 2070 SUPER 8 GB | Qwen4-35B-A3B UD-IQ4_XS | 2,793 | 154 | yes | [Inferometer](https://inferometer.fyi/r/ki9NxKG79I68) |
| the same | NemoChonk Nano UD-Q4_K_XL | 2,175 | 63 | no | [Inferometer](https://inferometer.fyi/r/7ueunbtH4pkE) |
| GTX 1080 8 GB (an older version, 25 December) | Qwen4-35B-A3B UD-IQ4_XS | 670 | 43 | no | [Inferometer](https://inferometer.fyi/r/hoDEMq5NGPV7) |

Tokens per second. Drafting guesses text that repeats, and Inferometer 0.2.5 writes very repetitive text, so Qwen4's 154 is above what
new text gets: about 97 without drafts. Other cards, from a GTX 1660 SUPER to an RTX 2080 Ti, so far have [short tests of our
own](docs/oldgpu/SPEED.md).

### Benchmark your PC

[Inferometer](https://inferometer.fyi) is the official place for Tegel benchmarks. Please upload your runs there, whatever your card
is: this table grows from them. `tegel bench` starts a server, measures it with Inferometer's client, shows the result and asks
whether to upload it:

```sh
bin/tegel bench --config basalt_config.json
```

With [Inferometer's own client](https://inferometer.fyi/download/) and a server that runs already:

```sh
inferometer run --endpoint http://127.0.0.1:8080 --profile quick --upload
```

Either run belongs there. [What is measured, what is sent, and the options](docs/community.md).

## Documentation

- **On old cards:** [long chats](docs/oldgpu/LONG_CONTEXT.md), [memory](docs/oldgpu/MEMORY.md), [tensor types](docs/oldgpu/TENSOR_TYPES.md),
  [SSD wear](docs/oldgpu/SSD_WEAR.md), [speed](docs/oldgpu/SPEED.md).
- **Settings:** [configuration](docs/configuration/index.md), [several cards](docs/configuration/gpus.md), [API](docs/api.md).
- **Develop:** [the old-GPU build](docs/oldgpu/BUILD.md), [speed techniques by model](docs/oldgpu/TECHNIQUES.md),
  [contributing](CONTRIBUTING.md).
- **Questions and faults:** the [issues](https://github.com/inferometer/tegel/issues), with the output of `bin/tegel doctor` and the line you
  start Tegel with. Take paths, user names and API keys out first: `doctor` shows where your Python is.

The rest of `docs/` comes from Basalt. Its ready packs and its requirements are for RTX 50 cards (Blackwell).

## Tegel and Basalt

Tegel is built on [Basalt](https://github.com/jesdga95/basalt) by jesdga and its contributors: the server, the web page, the pack format
and most of the engine are theirs. For an RTX 50 card, use Basalt. The program is `tegel` here; `basalt` starts it too.

## Credits

- **Basalt:** [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT), which Tegel is a fork of.
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) to Basalt.

## License

MIT, see [LICENSE](LICENSE).
