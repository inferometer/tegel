# Install Tegel from a release

The archives hold the compiled program, the server with its own Python, the converter for GGUF files, and Inferometer's client for
`tegel bench`. They need no compiler, no CUDA toolkit and no Python on the PC, only NVIDIA's driver. For an RTX 50 card use [Basalt](https://github.com/jesdga95/basalt).

## 1. Check your computer

- **Card and driver:** run `nvidia-smi`. It shows the card and the driver's version.

  | Card | Archive | Driver |
  |---|---|---|
  | GTX 16, RTX 20, RTX 30 | `gtx16-rtx20-rtx30` | 580 or newer |
  | GTX 10, Tesla P100 | `gtx10` | 535 or newer |

  A PC with a GTX 10 and an RTX card needs a [build from source](../README.md#build-from-source) to use both.
- **System:** Linux x86-64 with glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later), or Windows 10 or 11, 64 bit.
- **CPU:** AVX2, which nearly every PC since 2015 has.
- **RAM and disk:** the [README](../README.md#what-you-need) has the numbers for the first model, and `tegel setup` shows them for each.

**Windows is experimental.** Its archives are compiled and started by GitHub, but nobody has run a model with them on a card yet. Tell
us how it goes in the [issues](https://github.com/inferometer/tegel/issues), good or bad.

## 2. Unpack

Take the archive for your card and system from the [releases](https://github.com/inferometer/tegel/releases), for example
`tegel-v0.18.0-linux-x64-gtx16-rtx20-rtx30.tar.gz`. To check the download, compare it with `SHA256SUMS` on the same page: `sha256sum FILE` on Linux, `Get-FileHash FILE` in PowerShell.

Unpack it, on Linux with `tar xzf FILE`. The new folder holds `bin`, `serve`, `python` and more; it can lie anywhere, but its parts belong
together. To check the installation, open a terminal in it:

| System | Command |
|---|---|
| Linux | `bin/tegel doctor` |
| Windows | `.\bin\tegel.exe doctor` |

It says what is missing. That cuBLAS is not installed is no fault: Tegel's own runtimes do not need it. Only Basalt's
for DeepSeek-V4.1-Flash, ERNIE-5.5-Flash and the pictures of Hy4-flash do.

## 3. Set it up

`bin/tegel setup` asks in the terminal, `bin/tegel setup --web` in the browser; on Windows a double click on `bin\tegel.exe` opens the
browser. [What it does](setup.md).

## By hand

The [README](../README.md#by-hand) shows the way with Qwen4, and the page of each model has its convert command. Those pages write
`.venv/bin/python`, the Python of a source build. In an archive it is another one:

| System | Python | Program |
|---|---|---|
| Linux | `python/bin/python3` | `bin/tegel` |
| Windows | `python\python.exe` | `.\bin\tegel.exe` |

On Windows also put each command on one line, without the `\` at the line ends. A model that needs a login on Hugging Face goes this way too:
download its GGUF files in the browser and convert them with the command of the same model family.

## Update

Unpack the new archive into a new folder beside the old one, not over it, and move `models` and `basalt_config.json` from the old folder to
the new one. The `.basalt` files can be used again, and so can the chats on disk. Only Qwen4-35B-A3B
on RTX 20 and RTX 30 cards reads chats from before 0.16.0 again, once ([why](oldgpu/PROMPT_ATTENTION.md)). What `tegel tune` found is in
`basalt_config.json`; to take it back later with `tegel tune --undo`, move `basalt_config.tune.json` and the older settings files (`basalt_config-2.json` and so on) too.

Tegel 0.18.0 follows 0.17.0, and that one 0.16.0 and v0.10.0-tegel.5: before 0.16.0 a release had the number of the Basalt it was made from.
