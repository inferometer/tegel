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
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | all, also two together | Tested on the most cards. Start with this one |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md#on-gtx-10-rtx-20-and-rtx-30-cards) | measured on RTX 20 and RTX 30, alone and together | Its experts take 40 GiB, most of it in RAM |
| [NemoChonk Nano](docs/models/mistral5.md#on-rtx-20-and-rtx-30-cards) (`mistral5`) | RTX 20 and RTX 30, alone and together; never run on a GTX 10 | 64 GB of RAM is the size to have |
| [Nemotron Cascade 3](docs/models/nemotron-cascade3.md) | GTX 10, RTX 20 and RTX 30; two RTX cards together | Fast at reading long prompts. One conversation at a time |

**Less tuned**: they run and their output was checked, but expect less speed.

| Model | Cards | Good to know |
|---|---|---|
| [Inkling 2 Mini](docs/oldgpu/INKLING2.md) | GTX 10, RTX 20 and RTX 30; two RTX cards together | Two cards write about a quarter faster than one. Tested with prompts up to 32,000 tokens |
| [Qwen3.8-27B](docs/oldgpu/QWEN38_27B.md) | GTX 10, RTX 20 and RTX 30 | Not a mixture of experts, so it should fit in VRAM: two 8 GB cards wrote 21 tok/s, 34 with drafting; one wrote 5 to 8 |
| [Muse Glimmer 1.5](docs/models/museglimmer.md#cards-without-fp4-tensor-cores) | GTX 10, RTX 20 and RTX 30 | The same: two 8 GB cards wrote 21 tok/s, 37 with drafting on code; one wrote 4 to 8 |

Qwen4-35B-A3B and Qwen3.8-Flash-Next also read [pictures and video](docs/oldgpu/PICTURES.md). Inkling 2 Mini reads [pictures](docs/oldgpu/INKLING2.md#pictures): three drawn test pictures were answered right on RTX A4000 cards, none has been read on a GTX 10 or RTX 20 yet. Qwen3.8-27B and Muse Glimmer 1.5 read pictures too, each with three drawn test pictures answered right on an RTX A4000 ([27B](docs/oldgpu/QWEN38_27B.md#pictures-and-video), [Muse](docs/models/museglimmer.md#cards-without-fp4-tensor-cores)); their video is written and not tested, and no GTX 10 or RTX 20 has read a picture with them. NemoChonk's pictures are written and have not run with the model. The other models above read text only.

Two more models run. [Gemma 4 26B A4B](docs/oldgpu/GEMMA4.md) answers as llama.cpp does (compared on two RTX A4000 with UD-IQ2_XXS) and reads and writes faster than llama.cpp on a GTX 1080 and an RTX 3070 (UD-IQ4_XS, part of the experts in RAM, prompts of 4,096 to 32,768 tokens). On an RTX A4000 that holds every expert (UD-IQ2_XXS), an earlier version read a prompt of 2,048 tokens faster than llama.cpp, and read longer ones and wrote slower. It is not in setup. [Qwen3.6-35B-A3B](docs/oldgpu/QWEN36_35B.md) was run with UD-IQ2_M on an RTX 3060 12 GB, an RTX 2070, an RTX 3070 and a GTX 1080 and answers as llama.cpp does (compared on the RTX 3060). Setup has it in another size, [UD-IQ3_XXS](docs/oldgpu/QWEN36_35B.md#ud-iq3_xxs), behind every other model, because its accuracy is not measured in chats past 6,000 tokens. **Not yet**: the other models. GTX 16 cards have run Qwen4 and small Qwen3.5 models only.

Which quantization types to use for each: [tensor types on old GPUs](docs/oldgpu/TENSOR_TYPES.md). A Tesla V100 (Volta, sm_70)
runs Qwen4-35B-A3B, Qwen3.8-27B and Muse Glimmer 1.5 from a source build of the GTX 10 kind with `70-real` in its list; the release
archives hold no code for it. It computes as a GTX 10 does: [its figures](docs/oldgpu/SPEED.md).

## Quickstart

### What you need

- Linux x86-64 (Ubuntu 22.04, Debian 12, Fedora 36 or newer), a CPU with AVX2, and an NVIDIA card with this driver: 580 or newer for GTX
  16, RTX 20 and RTX 30, 535 or newer for GTX 10. Windows is experimental: the program is built for it, but nobody has run a model with
  it on a card yet. WSL2 has not been tried.
- 32 GB of RAM for the size of Qwen4 that setup recommends on most PCs. With 16 GB setup takes a smaller one, UD-IQ3_XXS, unless the card
  has 16 GB. With less than 12 GB of VRAM a part of its experts is then read from the SSD, which is slower.
  UD-IQ1_S is clearly less accurate, for PCs where nothing larger starts.
  [What the RAM does](docs/oldgpu/MEMORY.md).
- 70 GB of free disk for that model: 32 GB of downloads and Tegel's own file made from them. The downloads can go afterwards.

### Start

1. Download the archive for your card from the [releases](https://github.com/inferometer/tegel/releases): `gtx16-rtx20-rtx30` or `gtx10`,
   for Linux or Windows.
2. Unpack it. Python and everything else it needs is inside.
3. Start the setup: on Linux `bin/tegel setup` in a terminal in the new folder, on Windows a double click on `bin\tegel.exe`.
4. Pick a model and its size. Setup downloads it, converts it, proposes settings and starts Tegel. A stopped download goes on the next time.

When the page opens, press Chat, or point an OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

[The setup's page](docs/setup.md) says what it does in each step, how to use it in the browser on Linux, how to take another model from
Hugging Face, and how to start Tegel from the desktop. [The install page](docs/install.md) has the checks before and the updates after. A
longer context, a second card and every other setting: [configuration](docs/configuration/index.md) and
[multi-GPU](docs/configuration/gpus.md).

### By hand

The same without the setup. There are no ready packs for old cards: download a GGUF and convert it. Here it is Unsloth's Qwen4-35B-A3B in
IQ4_XS, the two files in the folder `UD-IQ4_XS` of
[its page](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS), saved in `models/UD-IQ4_XS`. Name the first one:

```sh
bin/tegel doctor        # checks the driver, the card and the packages
python/bin/python3 tools/convert/convert.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --compat-bf16 --no-vision --name Qwen4-35B-A3B --out models/Qwen4-35B-A3B-UD-IQ4_XS.basalt
```

`python/bin/python3` is the archive's own Python. In a source build it is `.venv/bin/python`, as the pages of the models write it. Each of
them has its own convert command.

The example leaves out the model's draft layer, so it drafts only where the reply repeats text of the conversation. On old
cards that layer is a [pack of its own](docs/models/qwen4-35b-a3b.md#drafting).

Save this as `basalt_config.json`, start the server, and open <http://127.0.0.1:8080> when the terminal says `loaded`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-UD-IQ4_XS.basalt", "alias": "qwen4", "gpu": 0, "kv": "fp16", "max-context": 131072 }],
  "server": { "port": 8080 }
}
```

```sh
bin/tegel serve --config basalt_config.json
```

The room for the 131,072 tokens is taken as a chat grows, so a short chat loses little speed to them. A card with 6 GB takes a smaller
`max-context`; the message at the start says how much fits.

## Build from source

This takes the place of the archive above; `bin/tegel setup` works the same afterwards. For developers there are also [the old-GPU
build](docs/oldgpu/BUILD.md) and [its container](docs/oldgpu/TOOLCHAIN.md). A build needs:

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
30. A Tesla P100 takes `60-real` in place of `61-real`, a Tesla V100 `70-real`.

An RTX 20 card with a driver older than 580 can use this older toolkit too: build with `75-real`. Measured on an RTX 2080 Ti with
driver 570, where the CUDA 13 build finds no card and `tegel doctor` names the driver: the 12.9 build's kernel tests pass,
Qwen4-35B-A3B gives the logits measured on other RTX cards, and Qwen3.8-27B reads 16,384 tokens at 760 tok/s
([its page](docs/oldgpu/QWEN38_27B.md#one-card-that-holds-it)). The release archives
do not hold that combination.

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

- **On old cards:** [long chats](docs/oldgpu/LONG_CONTEXT.md), [a long prompt's rounding](docs/oldgpu/PROMPT_ATTENTION.md), [memory](docs/oldgpu/MEMORY.md), [tensor types](docs/oldgpu/TENSOR_TYPES.md),
  [SSD wear](docs/oldgpu/SSD_WEAR.md), [speed](docs/oldgpu/SPEED.md).
- **Settings:** [the setup](docs/setup.md), [configuration](docs/configuration/index.md), [several cards](docs/configuration/gpus.md), [API](docs/api.md).
- **Develop:** [the old-GPU build](docs/oldgpu/BUILD.md), [speed techniques by model](docs/oldgpu/TECHNIQUES.md),
  [contributing](CONTRIBUTING.md).
- **Questions and faults:** the [issues](https://github.com/inferometer/tegel/issues), with the output of `bin/tegel doctor` and the line you
  start Tegel with. Take paths, user names and API keys out first: `doctor` shows where your Python is.

The rest of `docs/` comes from Basalt. Its ready packs and its requirements are for RTX 50 cards (Blackwell).

## Tegel and Basalt

Tegel is based on [Basalt](https://github.com/jesdga95/basalt) 0.10.0 by jesdga and its contributors: the server, the web page, the pack format
and most of the engine are theirs. For an RTX 50 card, use Basalt. The program is `tegel` here; `basalt` starts it too.

## Credits

- **Basalt:** [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT), which Tegel is a fork of.
- **Basalt-Ampere:** [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (MIT), Basalt for RTX 30 cards. Its conversion
  guards for these cards are adapted here, and its fast prompts on an RTX 3070 showed where Tegel's could be faster.
- **basalt-sm86-port:** [2TimesMeta/basalt-sm86-port](https://github.com/2TimesMeta/basalt-sm86-port) (MIT), whose number converters and Q8 prompt
  product for RTX 30 cards are adapted here.
- **Basalt-Ada:** [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (MIT), Basalt for RTX 40 cards, whose ZHA attention is ported here.
  The idea to use ZHA ([arXiv 2610.42112](https://arxiv.org/abs/2610.42112)) came from CrownedSilverFox's index for Inkling 2 in
  PolyStrata ([#336](https://github.com/simplexai-labs/PolyStrata/pull/336)).
- **strata-relic:** [KyokoTanaami/strata-relic](https://github.com/KyokoTanaami/strata-relic) (MIT), a Strata fork for one RTX 3060, whose wide
  windows for copied text gave the idea of `--copy-window`. No code of it is used.
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter
  and [tlwu](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2)'s for NemoChonk.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) to Basalt.

## License

MIT, see [LICENSE](LICENSE).
