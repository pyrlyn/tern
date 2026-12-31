---
title: Remaining work
tags:
  - tern
  - overview
---

# Remaining work

State as of 2026-12-31. tern runs Ternary Bonsai 27B on Apple Silicon, with optional speculative
decoding (`--draft`, off by default). Decode speed is level with or slightly above llama.cpp and
MLX-LM; prefill of long prompts is behind both ([[REPORT]]). There is no release. Of the 27 task
cards one is in progress and none is closed. This note groups them; the cards in
[plan/README.md](../plan/README.md) stay the record of detail, and
[plan/moe-dspark.md](../plan/moe-dspark.md) has the order of the pull requests.

Priorities: P1 decides whether the speed goals can be judged or met, P2 is planned scope, P3 waits
for hardware or is polish.

## P1

- [ ] **Baselines on a quiet machine.** All published numbers were measured under load. Done when
      the comparison runs at a load below 4, includes Atomic Engine and `--draft`, and [[REPORT]]
      quotes it. Cards: [T1](../plan/T1/task.md), [T10](../plan/T10/task.md), last step of [T3](../plan/T3/task.md).
- [ ] **Faster prefill.** Long prompts are 25 to 31% behind llama.cpp and 13 to 21% behind MLX-LM.
      Done when prefill and time to first token beat both with the same tokens. Card: [T4](../plan/T4/task.md).
- [ ] **Cheap verification of 4 to 8 tokens.** Every block draft depends on it. Done when a pass of
      4 costs at most 1.4 plain tokens and a pass of 8 at most 2.0. Card: [T23](../plan/T23/task.md).

## P2

- [ ] **Block drafts.** DSpark for Bonsai, then for MoE models, and a draft of 7 to 8 tokens.
      Cards: [T24](../plan/T24/task.md), [T25](../plan/T25/task.md), [T26](../plan/T26/task.md). Needs [T23](../plan/T23/task.md). One MoE draft head has no license and cannot
      be used until its author confirms one.
- [ ] **MoE models in memory.** `.tern` version 2, a converter for Qwen3.5-35B-A3B, decode and
      the batched pass. Done when the tokens equal MLX-LM. Cards: [T11](../plan/T11/task.md), [T12](../plan/T12/task.md), [T13](../plan/T13/task.md), [T14](../plan/T14/task.md).
- [ ] **Models larger than memory.** Experts streamed from the SSD under one memory budget.
      Cards: [T15](../plan/T15/task.md), [T16](../plan/T16/task.md), [T17](../plan/T17/task.md), [T18](../plan/T18/task.md), [T19](../plan/T19/task.md). Needs the MoE cards.
- [ ] **Inkling 2 Mini and the 2x gate.** Conversion, the looped architecture, hot-core residency
      and the final comparison. Cards: [T20](../plan/T20/task.md), [T21](../plan/T21/task.md), [T22](../plan/T22/task.md), [T27](../plan/T27/task.md).
- [ ] **2x on macOS.** Fused kernels and the bar of at least twice the fastest baseline on every
      metric. Cards: [T5](../plan/T5/task.md), [T7](../plan/T7/task.md).
- [ ] **Backend interface.** Put Metal behind the interface in [[backend-abstraction]]. Done when
      tokens and speed are the same as before the split. Card: [T6](../plan/T6/task.md). Linux and Windows need it.

## P3

- [ ] **More weight formats.** Multi-row kernels for Q8_0 and f16. Card: [T2](../plan/T2/task.md).
- [ ] **Linux and Windows.** Cards: [T8](../plan/T8/task.md), [T9](../plan/T9/task.md). They need the backend interface and hardware
      that is not available today ([[cross-platform-plan]]).
- [ ] **Choose a license.** The repository has no LICENSE file; one is needed before a release.
- [ ] **Refresh the notes.** [[Build]] describes one CI job and one tested source file, while
      [build.zig](../build.zig) and [the workflow](../.github/workflows/ci.yml) have more.
      [[cross-platform-plan]] says that the backend design is in a separate pull request, but
      [#8](https://github.com/pyrlyn/tern/pull/8) is merged.

## Not planned

Tokenization, sampling and a library API are not in tern ([[Overview]]). They have no task cards.

## In progress

No pull requests are open. Dependency updates are tracked in [#24](https://github.com/pyrlyn/tern/issues/24).
