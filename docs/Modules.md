---
title: Modules
tags:
  - tern
  - module
---

# Modules

The executable is one Zig module rooted at [src/main.zig](../src/main.zig). How the parts work
together is in [[Architecture]].

## src/main.zig

The command line and the generation loop.

- `main` dispatches `gen`, `prof` and `bench` ([[Usage#Commands]]) and holds the decode loop
  with its ring of in-flight command buffers.
- `Options.parse` reads the `--flag value` pairs; `Options.draftConfig` derives the settings of
  the draft model's engine.
- `prefill` encodes the prompt in batches and feeds the draft model in the same command buffers.
- `profile`, `profileWith` and `profilePass` implement `tern prof`; `benchMatmul` implements
  `tern bench`.

Depends on every other source file. It calls the C library directly for the clock and for file
and standard output.

## src/engine.zig

The forward-pass encoder: buffers, pipelines and the dispatches of a pass.

- `EngineOf(cfg)` returns the engine type for a model shape; `Engine` and `DraftEngine` are its
  two instances.
- `init` opens a model on the default device; `initOn` opens it on a device and kernel library
  that are already set up, which is how the draft model shares them with the main model.
- `Config` holds the context size, the largest batch and the kernel choices.
- Encoding entry points: `encodeToken` (one token, optionally with the head), `encodeBlock`
  (a batch without the head, for prefill), `encodeVerify` (a batch with the head that leaves the
  recurrent states alone), `encodeCommit` (state replay for accepted tokens), `encodeHead`,
  `encodeEmbed` and `encodeLayer`.
- `encodeCommitAt`, `encodeFeedAt` and `dynInit` are the variants that read position and batch
  from parameter blocks in GPU memory (`Dyn`), used by chained passes.
- `matmul` selects the matrix kernel by batch size; `batchFit` returns the largest batch one
  pass can carry.
- `Part` enumerates the kernel classes that `tern prof` times separately; the `mask` field
  switches classes off for profiling.

Depends on `metal.zig`, `model.zig` and the embedded source of `kernels.metal`.

## src/kernels.metal

Every compute kernel, in Metal Shading Language. The file is embedded in the binary with
`@embedFile` and compiled when the engine starts. Kernel families, by the pipeline names the
engine requests:

- Embedding: `embed`, `embed_a4`.
- Normalization and activation: `add_rmsnorm`, `swiglu`.
- Ternary matrix products: `gemv_t2_*` for one token, `gemm_t2_r*b*` lane kernels,
  `gemm_t2_tile` and `gemm_t2_tile8` with `gemm_reduce`.
- 4-bit matrix products for the draft model: `gemm_a4_*`.
- Gated delta net: `gdn_conv`, `gdn_qk_norm`, `gdn_step` and `gdn_step_sg`, `gdn_out_norm`.
- Full attention: `attn_prep`, `attn_scores`, `attn_softmax` and `attn_softmax_sg`, `attn_out`
  and `attn_out_sg`.
- Token pick: `argmax`.
- Chained speculation: `chain_draft`, `chain_accept`.
- Load: `touch_pages`.

The parameter structs of the kernels mirror the `extern struct` blocks in `src/engine.zig`;
field order has to match on both sides.

## src/metal.zig

Metal bindings through the Objective-C runtime: `Device`, `Library`, `Pipeline`, `Buffer`,
`Queue`, `CommandBuffer`, `Encoder`, `Size` and `Pool` (an autorelease pool scope). `init`
registers every selector once; the encode path then performs direct `objc_msgSend` calls with
pre-resolved selectors. `CommandBuffer.gpuSeconds` is the source of the GPU timings.

Depends on the `objc`, `Foundation` and `Metal` system libraries.

## src/model.zig

- `cfg` and `cfg_draft`: the shapes of the main and the draft model as compile-time constants.
- `File.open_` maps a `.tern` file of version 1 or 2 read-only and checks its header;
  `File.find` and `File.findFmt` look a tensor up by name and return its offset, rows, columns
  and data type; `Tensor.expertOffset` gives the place of one expert ([[tern-format]]).
- `File.shape` parses the model description of a version 2 file into a `Shape`.

Depends on the C library (`open`, `lseek`, `mmap`).

## src/draft.zig

The part of speculative decoding that needs no GPU, with its unit tests
([[Build#Test]]).

- `find` and `fill`: prompt lookup and writing the draft continuation.
- `Policy`: the ladder of pass sizes, the pause after losses and the per-size statistics.
- `Gate`: the timed choice between draft-model passes and plain tokens.

No dependencies beyond the Zig standard library.

## src/chain.zig

`Chain` holds the control buffer and the GPU-held parameter blocks of chained draft-model
passes. `start` sets up a chain at a position, `encodePass` encodes one pass, and `after` reads
the position a completed pass ended at ([[Architecture#Speculative decoding]]).

Depends on `engine.zig` and `metal.zig`.

## tools/convert.py

Converter from an MLX model directory to a `.tern` file, for the 2-bit main model and the 4-bit
draft model ([[Usage#Convert a model]]). Needs Python with NumPy.

## tools/tern_format.py

Writes versions 1 and 2 of the file, with the expert slabs of version 2 ([[tern-format]]).
`tools/test_tern_format.py` checks it and the converter ([[Build#Test]]).

## bench/

- `prompts/`: the three prompt texts.
- `rendered/`: the prompts after the chat template, as text and as token ids. Every engine is
  fed these ids.
- `compare.py`, `mlx_bench.py`, `llama_bench.py`, `tern_bench.py`, `draft_accept.py`: the
  benchmark scripts ([[Usage#Benchmarks]]).
- `results/`: result files of the runs described in [[REPORT]]. `results/raw/` is ignored by git.

## brand/

Logo and icon files in SVG and PNG, described in [brand/README.md](../brand/README.md).
