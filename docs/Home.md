---
title: tern documentation
tags:
  - tern
  - moc
---

# tern documentation

tern is an inference runtime for ternary LLMs on Apple Silicon, written in Zig with Metal compute
kernels. This note is the map of the vault.

## Start here

- [[Overview]]: what tern is, what works today and what is planned.
- [[Usage]]: converting a model, the `tern` commands and their options, the benchmark scripts.
- [[Build]]: toolchain, build and test commands, what CI runs.

## How it works

- [[Architecture]]: components, the path of a token, speculative decoding, the `.tern` file.
- [[Modules]]: one section per source file and tool, with entry points.

## Measurements and research

- [[REPORT]]: benchmark results, conditions of the runs, accepted and rejected candidates.
- [[RESEARCH]]: survey of 37 techniques for fast LLM inference and how each applies here.

## Design and plans

- [[remaining-work]]: what is left to do, by priority, with links to the task cards.
- [[backend-abstraction]]: design of the compile-time backend interface (not implemented).
- [[cross-platform-plan]]: platforms, baselines and the speed bar for macOS, Linux and Windows.
- [[zig-llm-inference-plan]]: the original plan tern grew out of, kept as a historical document.

## Root files

- [README.md](../README.md): short introduction, build and run commands.
- [plan/README.md](../plan/README.md): goals, decisions, findings and the task folders `plan/T1`
  to `plan/T27`.
- [plan/moe-dspark.md](../plan/moe-dspark.md): design of the MoE, SSD streaming and DSpark track.
- [ideas.md](../ideas.md): ideas that are not approved tasks.
- [brand/README.md](../brand/README.md): logo and icon files and how to use them.
- [AGENTS.md](../AGENTS.md): rules for working in this repository.
