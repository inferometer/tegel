# Contributing to Tegel

Tegel runs large language models on older NVIDIA cards: GTX 10 and Tesla P40/P100, GTX 16, RTX 20 and RTX 30. It is a fork of
[Basalt](https://github.com/jesdga95/basalt), which is built for RTX 50 cards. Bug reports, speed runs, fixes, kernels and docs are all welcome.

## Ways to help without code

- **Report a problem** in the [issues](https://github.com/inferometer/tegel/issues): your card(s), driver, RAM, operating system, the model file,
  the command, and the server's log. Take chats, paths and keys you do not want public out of the log first.
- **Measure your PC:** `tegel bench --model PACK`, then upload the run to [Inferometer](https://inferometer.fyi) ([how](docs/community.md)).
  Runs from cards we do not own help most: GTX 1080 Ti, Tesla P40 and P100, RTX 2080 Ti, 3060, 3080, 3090.
- **Ask for a model or a quant** in an issue, with a link to the file.

## What belongs here

- **Older NVIDIA cards, Linux and Windows.** Work for RTX 50 cards belongs in [Basalt](https://github.com/jesdga95/basalt). Its code for those cards
  stays in this repository so that its changes keep merging, but Tegel does not build it: leave it as it is.
- **No AMD, Intel or Apple backends,** and no layers that would prepare for one.
- **Every supported card counts.** RTX 20 and RTX 30 have tensor cores and GTX 10 does not. A change for one family leaves the others' output
  and speed as they were. If a family cannot do something, say so in a clear message instead of crashing.
- **Not only our PCs.** Choices that depend on the machine are measured on that machine or taken from its memory sizes, never fixed to
  one card, and the user can override them.

## Where code goes

| What | Where |
| --- | --- |
| A model's runtime for older cards | `src/models/<model>/oldgpu/` (Qwen4 and Qwen3.8 Flash Next: `src/models/qwen4exp/oldgpu*`) |
| Code that two or more models use | `src/oldgpu/`, `src/backend/` |
| The server, setup and web page | `serve/` |
| Converting GGUF files | `tools/convert/` |
| Techniques, and which model uses which | [docs/oldgpu/TECHNIQUES.md](docs/oldgpu/TECHNIQUES.md) |

- **Write it once.** Look for the feature in another model first. When a second model needs it, move it to shared code.
- **A new kernel file** that our runtimes need is named in `cmake/oldgpu_kept.cmake`; otherwise it is not built.
- **Operating system calls** stay in the platform layer ([platforms](docs/platforms.md)), and log lines go through `include/basalt/log.hpp`.
- **Settings are flags or config entries,** never environment variables. A new flag needs a reason a user would understand.
- **Build structure:** `nvcc` compiles a `.cu` file on one core, so keep each to a minute or two: one file per variant of a large kernel, shared device
  code in a header without kernels, and no `.cu` that includes another (`tools/check_cu_includes.sh`).
- **No dead code.** Whatever nothing uses any more is removed, without an alias.

## Accuracy

Speed is never bought silently with quality.

1. **Same output:** show that the logits are identical to the previous build, for a short and a long prompt.
2. **Slightly different output** (rounding, number formats, order of sums): measure it against exact arithmetic over whole conversations and long
   prompts (16,000 and 32,000 tokens), and give the KL divergence, how often the likeliest token is the same, and the uncertainty
   ([quality suite](docs/precision/quality-suite.md)). It may become the default only if it is as good as before within that uncertainty.
3. **Measurably worse but useful:** a flag, off by default, with its price in the docs.

Not accepted at any speed: leaving out experts or layers. Weights are rounded once: from the original, or as the GGUF holds them.

Every new or changed kernel comes with a test that compares it with a plain CPU calculation, for the model's real sizes and for different
numbers of rows. A row's result must not depend on how many rows are computed with it.

## Speed

- Compare two builds in one session, in the order old, new, new, old, with nothing else running, and leave out the first run.
- Always give the card, the model and quant, the prompt length, how many tokens were written, whether a drafter was on, the power limit and the
  commits. A speed without its quant and prompt length tells nobody anything.
- Show prefill and decode, even if only one was meant to change.
- Mark numbers that are calculated or expected, not measured.

## Commits and pull requests

- Small commits that each build, with messages like `area: what it does`. Add commits instead of amending or force-pushing.
- One topic per pull request. Search the open ones first, then fill in the [template](.github/PULL_REQUEST_TEMPLATE.md); "n/a" with a reason is fine.
- No personal data, addresses, keys, scratch files or generated reports in the repository.
- Code comments say what the code does and why, briefly. Measurements and history belong in the commit or the docs.
- **Work done with AI tools is welcome** under the same rules. You answer for it: run it, read it, and do not claim a test you did not run.

## Using other projects' work

Ideas and code from other projects are welcome if their licence allows it. Keep the original copyright notice in the file, add the project to
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and to the credits in the [README](README.md), and name the authors as `Co-Authored-By` in the commit.
Something that would help Basalt's own cards too is best offered to Basalt as well.

## Building and testing

[Building](docs/oldgpu/BUILD.md) explains the two builds: `modern` for GTX 16, RTX 20 and RTX 30, `legacy` for GTX 10. Before a pull request, run the
Python tests (`python -m pytest`) and the tests of what you changed. If you do not have a card of some family, say so; we can test it on ours.

## License

Tegel is under the MIT license, like Basalt. By contributing you agree that your work is licensed under the same terms ([LICENSE](LICENSE)).
