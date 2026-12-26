# Install Tegel from a release

The archives hold the compiled program, the server, the converter for GGUF files, and Inferometer's client for `tegel bench`. They need
no compiler and no CUDA toolkit, only NVIDIA's driver. For an RTX 50 card use [Basalt](https://github.com/jesdga95/basalt).

## 1. Check your computer

- **Card and driver:** run `nvidia-smi`. It shows the card and the driver's version.

  | Card | Archive | Driver |
  |---|---|---|
  | GTX 16, RTX 20, RTX 30 | `gtx16-rtx20-rtx30` | 580 or newer |
  | GTX 10, Tesla P100 | `gtx10` | 535 or newer |

  A PC with a GTX 10 and an RTX card needs a [build from source](../README.md#build-from-source) to use both.
- **System:** Linux x86-64 with glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later), or Windows 10 or 11, 64 bit.
- **CPU:** AVX2, which nearly every PC since 2015 has.
- **RAM and disk:** the [README](../README.md#what-you-need) has the numbers for the first model.
- **uv:** install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a new terminal. `uv --version` should answer.

**Windows is experimental.** Its archives are compiled and started by GitHub, but nobody has run a model with them on a card yet. Tell
us how it goes in the [issues](https://github.com/inferometer/tegel/issues), good or bad.

## 2. Unpack

Take the archive for your card and system from the [releases](https://github.com/inferometer/tegel/releases). To check the
download, compare it with `SHA256SUMS` on the same page: `sha256sum FILE` on Linux, `Get-FileHash FILE` in PowerShell.

Unpack it, open a terminal in the new folder (it holds `bin`, `serve` and `pyproject.toml`) and run:

```sh
uv sync
```

This makes the server's Python environment in `.venv`; leave it there. Then check the installation:

| System | Command |
|---|---|
| Linux | `bin/tegel doctor` |
| Windows | `.\bin\tegel.exe doctor` |

It says what is missing. That cuBLAS is not installed is no fault: Tegel does not need it on these cards.

## 3. Go on

Get a model and start the server as the [README](../README.md#2-get-a-model) shows. On Windows write `.\bin\tegel.exe` for `bin/tegel`
and `.venv\Scripts\python.exe` for `.venv/bin/python`, and put each command on one line, without the `\` at the line ends.

**To update,** unpack the new archive beside the old folder and run `uv sync` in it. The `.basalt` files and `basalt_config.json` can be
used again.
