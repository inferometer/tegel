<!--
One topic per pull request. State what changed and the evidence for it.
Read CONTRIBUTING.md first; it is the rulebook.
Write "n/a" and the reason for a section this change does not touch.
-->

## What this changes

<!-- The behaviour before and after. Name the model or the area. -->

## Why

<!-- The bug, the failure or the measurement. Link the issue if there is one. -->

## Change type

- [ ] Kernel or CUDA (needs a parity test and a microbench)
- [ ] Engine code outside the kernels (needs `basalt-bench` before and after)
- [ ] Changed numerics (needs the quality suite and the precision page)
- [ ] Python server, tools or CI (needs tests)
- [ ] Docs only

## Evidence

Fill the rows the change needs. For the rest write "n/a" and why.

| Check | Result |
| --- | --- |
| Parity (new or changed kernel) | max abs and rel error against the kernel it replaces, and against the CPU reference; output unchanged across batch and window width and token position |
| Microbench | µs per call, and GB/s or TFLOP/s against the bytes or FLOPs it moves |
| `basalt-bench` | ms per decode window and passes/s, before and after |
| Quality | greedy identity, or mean KLD, top-1 agreement and PPL ratio with error bars |
| Docs | the `docs/precision/` page updated with fresh numbers, or why none is needed |

## Benchmark conditions

<!-- Only when the PR makes a performance claim. How fast a card or a model is goes to Inferometer (docs/community.md): link the run here. -->

- Candidate revision:
- Baseline revision:
- Command and configuration:
- GPU power limit (W):
- Expert placement, pinned the same in both builds:
- ABBA, four numbers in run order:
- Raw output or durable artifact link:

## Tests run

<!-- The command and its result. If a test is missing, say why. -->

## Not in this PR

<!-- Follow-ups split out of this change, to keep it one topic. -->

## Checklist

- [ ] Commits are `area: what it does`, and each one builds. The branch is rebased on main, so the diff shows only this change.
- [ ] No new flag, or a default that replaces the old path after a measured run on the hardware where it is picked.
- [ ] Shared code stays model-agnostic, and other models keep their output and speed.
- [ ] Docs updated where the change alters behaviour or numbers.
- [ ] No personal names, serving configurations or hardware names in comments, messages or docs.
