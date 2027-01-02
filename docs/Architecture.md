---
title: Architecture
tags:
  - tern
  - architecture
---

# Architecture

tern is one executable. The CPU side, in Zig, does no arithmetic on the model: it maps the weight
file, builds the Metal pipelines once, and then encodes the forward pass of a token, or of a
batch of tokens, as a sequence of compute dispatches. All arithmetic happens in the kernels of
[src/kernels.metal](../src/kernels.metal). The source files are described one by one in
[[Modules]].

## Components

```mermaid
flowchart LR
    conv[tools/convert.py] -->|writes| file[(.tern file)]
    file -->|mmap| model[model.zig]
    model --> engine[engine.zig]
    main[main.zig] -->|ids, options| engine
    main --> draft[draft.zig]
    main --> chain[chain.zig]
    chain --> engine
    engine -->|dispatches| metal[metal.zig]
    metal -->|objc_msgSend| gpu[Metal: kernels.metal]
    gpu -->|token ids, timings| main
```

| Component | Role |
| --- | --- |
| [tools/convert.py](../tools/convert.py) | Repacks MLX safetensors into the `.tern` file |
| [src/model.zig](../src/model.zig) | Model shapes as compile-time constants, and the `.tern` reader |
| [src/engine.zig](../src/engine.zig) | Buffers, pipelines and the encoding of a pass, generic over the model shape |
| [src/kernels.metal](../src/kernels.metal) | Every compute kernel, compiled from source when the engine starts |
| [src/metal.zig](../src/metal.zig) | Metal bindings through the Objective-C runtime |
| [src/draft.zig](../src/draft.zig) | Prompt lookup, pass-size policy and the gate of speculative decoding |
| [src/chain.zig](../src/chain.zig) | Draft-model passes chained on the GPU |
| [src/main.zig](../src/main.zig) | The command line and the generation loop |

## The .tern file

The engine reads a flat weight file written by the converter and read by `File.open_` in
`src/model.zig`. [[tern-format]] describes both versions of the format. Version 1, which the
converter writes unless told otherwise:

- An 8-byte magic `TERN0001`, a 32-bit entry count and the 32-bit page size.
- A table of 80-byte entries from byte 16: a 48-byte name, the byte offset, the byte length,
  rows, columns and a data type (32-bit words, half floats or 32-bit floats).
- Every tensor starts on a 16 KiB page boundary, and tensors are stored in execution order.

The engine maps the file once and hands the mapping to Metal as a buffer without a copy
(`bufferNoCopy` in `Engine.initOn`). At load it runs a kernel that touches every page, so the
cost of wiring the weights lands in the load time and not in the first tokens.

What the converter changes relative to the MLX layout:

- Projections that read the same input vector are concatenated row-wise into one matrix (for a
  linear-attention layer: qkv, z, b, a; for full attention: q, k, v; for the MLP: gate, up), so
  each is one kernel launch.
- For the 2-bit model the per-group biases of matrices are dropped. The converter checks that
  the stored bias equals the negated scale, so a weight is `scale * (q - 1)`.
- For the 4-bit draft model the biases are kept: a weight is `scale * q + bias`.
- With tied embeddings the head entries point at the embedding table; nothing is copied.

Tensor names are `embed`, `L<i>.n1`, `L<i>.in`, `L<i>.out`, `L<i>.n2`, `L<i>.mlp`, `L<i>.down`,
`norm` and `head`, plus `L<i>.conv`, `L<i>.adt` and `L<i>.gnorm` for linear-attention layers and
`L<i>.qn` and `L<i>.kn` for full-attention layers. A matrix has a `.w` and a `.s` tensor, and a
`.b` tensor in the 4-bit model.

## Model shapes

The shapes are compile-time constants in `src/model.zig`: `cfg` for Ternary Bonsai 27B and
`cfg_draft` for Qwen3.5-0.8B. In both, every fourth layer uses softmax attention with a KV
cache; the other layers are gated delta nets with a recurrent state. `EngineOf(cfg)` in
`src/engine.zig` builds an engine type for a shape: `Engine` for the main model and
`DraftEngine` for the draft model. Both run on the same device and kernel library and can be
encoded into the same command buffers. Opening a file whose embedding table does not fit the
shape fails with `ModelShapeMismatch`.

## One pass, any batch

Every kernel takes a batch of tokens. A batch of one is decode, a larger batch is prefill, and a
batch of draft tokens is a verification pass. `matmul` in `src/engine.zig` picks the matrix
kernel by batch size, with the defaults of `Config`:

| Tokens in the pass | Kernel |
| --- | --- |
| 1 | Lane-split GEMV |
| 2 | Lane kernel for two tokens |
| 4 | Lane GEMM, 4 tokens per read of the weights |
| 8 to 15 | 8-token tile, any batch size |
| 16 and more | 32-token tile, any batch size |

The 4-bit draft model has its own three kernels: one token, two tokens, and 8 tokens per thread.

Ternary weights are unpacked with integer operations and multiplied as exact -1, 0 and +1. Sums
are computed in float and activations are stored as half floats. The order of every sum is part
of the contract with the reference tokens: the lane-split variants sum in a different order, so
each combination is checked against the reference before it is used
([plan/README.md](../plan/README.md), Decisions and Findings).

## The token stays on the GPU

The argmax kernel writes the next token id into the `tok` buffer and the embedding kernel of the
next step reads it from there. The CPU therefore does not need to see a token before it encodes
the next step, and the generation loop in `src/main.zig` keeps several command buffers in flight
(`--lookahead`, 2 by default, at most 8). After `init` the engine allocates nothing per token
and calls its own code directly; what remains per token is one command buffer, one encoder and
the `objc_msgSend` calls that encode it.

## Generation loop

`tern gen` runs in this order:

1. Open the main model, and the draft model if `--draft` is given, on the same device.
2. Parse the token ids into the GPU-visible `tok` buffer.
3. Prefill every prompt token but the last, without the head: in batches where the batch size
   allows it, then token by token in command buffers of 8. The draft model is fed in the same
   command buffers.
4. Decode. Step `s` produces `tok[s + 1]`. At each point the loop chooses between a
   prompt-lookup verification pass, a chain of draft-model passes, and plain tokens.
5. Print one JSON line with the timings and the tokens ([[Usage#gen]]).

## Speculative decoding

Speculation never changes the output: the main model verifies every proposed token and keeps
only the prefix it agrees with.

**Prompt lookup** (`src/draft.zig`, on by default). When the last tokens of the context occurred
earlier, `find` returns the longest earlier occurrence (up to 16 tokens, at least `--spec-min`)
and `fill` writes the tokens that followed it as the draft. `encodeVerify` runs the whole draft
in one batched pass and writes the greedy successor of every position into `pred`. The CPU
compares, accepts the matching prefix and takes one more token from the first prediction that
was not confirmed.

**No copies.** A verification pass reads the recurrent states of the linear layers and does not
write them (`State.peek`). The input projections of those layers are kept in `lin_proj`, and
`encodeCommit` replays the accepted tokens through the state kernels alone, at the start of the
next command buffer. The KV cache needs no rollback because rejected positions are overwritten
by later passes.

**Pass size.** `Policy` holds a ladder of pass sizes, 2, 4, 8 and the `--spec` limit. It starts
at the smallest, moves one size up after a fully accepted pass, falls back after a partial one,
and pauses for a growing number of plain tokens after a pass that yields at most two tokens.

**Draft model** (`--draft`, off by default). Where the prompt lookup finds nothing, the draft
model proposes one token and the main model checks it in a pass of two. `src/chain.zig` chains
these passes on the GPU. One pass, in one command buffer:

1. The main model commits the tokens the previous pass accepted.
2. The draft model is fed those tokens and picks the token after the last real one.
3. The `chain_draft` kernel writes that pick as the draft token.
4. The main model verifies the two positions without touching its recurrent states.
5. The `chain_accept` kernel accepts one or two tokens and writes the position and batch of the
   next pass into parameter blocks held in GPU memory.

Because acceptance happens on the GPU, the CPU keeps several passes in flight without reading
their outcome, as it does for plain tokens.

**Gate.** `Gate` in `src/draft.zig` times draft-model passes against plain tokens during the
run, runs the faster way, and retries the other at growing intervals. `--gate 0` turns it off.

What these mechanisms gain on each prompt, and under which conditions, is measured in [[REPORT]].

## Backends

The engine talks to Metal directly. A backend interface resolved at compile time, with CPU and
other GPU backends behind it, is designed in [[backend-abstraction]] and not implemented.
