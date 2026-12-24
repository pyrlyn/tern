---
title: Overview
tags:
  - tern
  - overview
---

# Overview

tern is an inference runtime for ternary LLMs on Apple Silicon. The host code is Zig, the compute
kernels are Metal Shading Language, and Metal is called through the Objective-C runtime, so the
binary has no dependencies beyond the system frameworks.

It runs one model family today: Ternary Bonsai 27B, a Qwen3.5 27B hybrid with 64 layers, of which
every fourth uses softmax attention and the rest are gated delta nets, stored with 2-bit ternary
weights. The correctness rule of the project is that greedy generation produces the same tokens
as MLX-LM on the three benchmark prompts.

## Who it is for

The repository is an engine and a measurement harness, not a packaged product. It is for work on
single-stream greedy decoding speed on a Mac: the command line takes token ids and prints
timings, and the benchmark scripts compare it with llama.cpp and MLX-LM on the same tokens.

## What works today

- Greedy generation of Ternary Bonsai 27B on Metal from a `.tern` weight file
  (`tern gen`, see [[Usage]]).
- A converter from MLX safetensors to `.tern` for the 2-bit main model and for a 4-bit draft
  model, Qwen3.5-0.8B ([tools/convert.py](../tools/convert.py)).
- Batched prefill, with one set of kernels serving decode, prefill and verification
  ([[Architecture#One pass, any batch]]).
- Speculative decoding with prompt-lookup drafts, on by default, with the same output as plain
  decoding ([[Architecture#Speculative decoding]]).
- An optional draft model (`--draft`), off by default, with passes chained on the GPU and a
  timing gate that falls back to plain tokens.
- Profiling commands: GPU time per kernel class (`tern prof`) and one matrix product in
  isolation (`tern bench`).
- A benchmark harness that interleaves llama.cpp, MLX-LM and tern and checks tokens against the
  MLX-LM reference ([bench/](../bench)).

## What is not there

- Tokenization. `tern gen` reads a file of token ids; the benchmark harness renders the prompts
  once with MLX-LM and stores the ids in [bench/rendered/](../bench/rendered).
- Sampling. Generation is greedy.
- Any backend other than Metal, and any platform other than macOS.
- A library API or a server. The only entry point is the `tern` executable.

## Planned

These are plans recorded in the repository, not implemented code:

- A backend interface resolved at compile time, with Metal as the first implementation
  ([[backend-abstraction]], task [T6](../plan/T6/task.md)).
- Linux and Windows backends and a speed bar per platform ([[cross-platform-plan]], tasks
  [T7](../plan/T7/task.md) to [T9](../plan/T9/task.md)).
- Mixture-of-experts models with SSD expert streaming and block drafts
  ([plan/moe-dspark.md](../plan/moe-dspark.md), tasks T10 to T27).

The full task list, the decisions and the findings so far are in
[plan/README.md](../plan/README.md).

## Goals and where it stands

The speed goals are stated in [README.md](../README.md) and [plan/README.md](../plan/README.md).
The measured results, the conditions they were taken under and the gap to the goals are in
[[REPORT]]; this note does not repeat them. The techniques considered, with sources, are in
[[RESEARCH]].

## Relation to other projects

tern does not depend on any other pyrlyn repository. The benchmarks need three things that are
not in the repository: the model files, MLX-LM in a Python virtual environment, and a build of
the PrismML fork of llama.cpp ([[Usage#Benchmarks]]).
