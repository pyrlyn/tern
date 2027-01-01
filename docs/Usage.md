---
title: Usage
tags:
  - tern
  - guide
---

# Usage

tern is used from the command line. Build it first ([[Build]]); the commands below assume the
repository root as the working directory.

## Convert a model

The engine reads its own `.tern` file ([[Architecture#The .tern file]]).
[tools/convert.py](../tools/convert.py) writes it from an MLX model directory (`config.json` and
`model.safetensors`). The source is opened read-only.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx-lm
```

Main model, Ternary Bonsai 27B in MLX 2-bit:

```bash
.venv/bin/python tools/convert.py --src ~/.lmstudio/models/prism-ml/Ternary-Bonsai-27B-mlx-2bit --out models/bonsai27b.tern
```

Draft model, Qwen3.5-0.8B in MLX 4-bit (only needed for `--draft`):

```bash
.venv/bin/python tools/convert.py --src models/qwen3.5-0.8b-4bit --out models/qwen35-08b.tern
```

| Option | Default |
| --- | --- |
| `--src` | `~/.lmstudio/models/prism-ml/Ternary-Bonsai-27B-mlx-2bit` |
| `--out` | `models/bonsai27b.tern` |
| `--format` | `1`; `2` adds a model description ([[tern-format]]) |

The converter accepts two quantizations: 2 bits with groups of 128 weights, and 4 bits with
groups of 64. It stops with an assertion on anything else. `models/` is ignored by git.

## Commands

`tern` without arguments prints the usage text. The commands are defined in
[src/main.zig](../src/main.zig).

| Command | Purpose |
| --- | --- |
| `tern gen <model.tern> <ids-file> <n-gen> [options]` | Greedy generation; prints one JSON line |
| `tern prof <model.tern> <position> <batch> [options]` | GPU time per token of each kernel class at a context position, best of 5; takes the main or the draft model |
| `tern prof <model.tern> <ids-file> 2 --draft <draft.tern>` | GPU time of the pieces of a chained pass of two after a real prompt, relative to a plain token |
| `tern bench <model.tern> <matrix> <iters> <batch> [options]` | One matrix product on one matrix of the model, for example `L0.mlp` |

### gen

```bash
./zig-out/bin/tern gen models/bonsai27b.tern bench/rendered/code_edit.ids 200 --eos 248046,248044
```

The ids file is text; every run of digits in it is one token id. Tokenization is not part of the
engine. `n-gen` is the number of tokens to generate and is capped by the context that is left.

The output is one JSON object on standard output:

| Field | Meaning |
| --- | --- |
| `engine`, `device` | `"tern"` and the Metal device name |
| `load_s` | Time to open the model, build the pipelines and wire the weight pages |
| `n_prompt`, `n_gen` | Prompt tokens read and tokens produced |
| `ttft_s` | Time from the start of prefill to the first generated token |
| `prefill_s`, `prefill_tps` | Prefill time, and prompt tokens divided by `ttft_s` |
| `decode_tps` | Tokens per second after the first token |
| `gpu_s`, `wall_s` | GPU time summed over the command buffers, and wall time |
| `lookahead`, `prefill_batch` | The settings used |
| `spec` | Per pass size of prompt-lookup speculation: passes, tokens produced, seconds |
| `draft` | Passes, tokens and seconds of the draft-model passes |
| `gate` | Switches of the gate and the cost per token it measured for each way |
| `tokens` | The generated token ids |

### Options

Options are `--flag value` pairs after the positional arguments.

| Option | Default | Meaning |
| --- | --- | --- |
| `--eos a,b` | none | Token ids that end generation (up to 8) |
| `--lookahead k` | 2 | Command buffers kept in flight during decode, 1 to 8 |
| `--prefill-batch n` | 32 | Tokens per batched prefill pass |
| `--spec n` | 32 | Speculative decoding: most tokens per verification pass; 0 turns it off |
| `--spec-min m` | 4 | Shortest repeated suffix that starts a verification pass |
| `--draft <draft.tern>` | off | Draft model for passes of two where the prompt lookup finds nothing |
| `--gate 0\|1` | 1 | With `--draft`: run its passes only while they are faster than plain tokens |
| `--dump dir` | off | Write the residual stream of the last prompt token after every layer, the final norm and the logits as binary files into `dir` |
| `--gemv <kernel>`, `--gemv-rows n` | `auto` | Single-token matrix kernel by name, and its rows per thread |
| `--gemm-rows r`, `--gemm-tokens t` | 2, 4 | Shape of the lane kernel for small batches |
| `--gemm-tile n`, `--gemm-tile8 n` | 16, 8 | Smallest batch that uses the 32-token tile and the 8-token tile; 0 turns a tile off |
| `--gemm-split 1\|2\|4` | 4 | Column split of the tiled kernel for matrices with few rows |
| `--gdn-sg 0\|1` | 1 | Lane-split kernel for the delta-rule step |
| `--attn-sg 0..3` | 1 | Lane-split attention kernels: bit 0 softmax, bit 1 value sum |

The kernel options exist for experiments. The lane-split kernels sum in a different order than
the serial ones, so a combination other than the default has to be checked against the reference
tokens before it is trusted ([plan/README.md](../plan/README.md), Findings).

Constraints enforced by the option parser:

- Speculation needs the lane-split state kernel. `--gdn-sg 0` turns speculation off, and
  combining it with a non-zero `--spec` is an error.
- `--draft` needs `--spec` of at least 2.

The maximum context is 4096 tokens (`Config.max_ctx` in [src/engine.zig](../src/engine.zig));
there is no option for it.

## Benchmarks

The scripts in [bench/](../bench) measure time to first token, prefill speed and decode speed on
three prompts (`free_text`, `code_edit`, `doc_qa`) and check the output against the MLX-LM
reference in `bench/results/mlx.json`. The results and how to read them are in [[REPORT]].

```bash
.venv/bin/python bench/compare.py --rounds 3
```

| Script | What it does |
| --- | --- |
| [bench/compare.py](../bench/compare.py) | Runs llama.cpp, MLX-LM and tern once per prompt in a rotating order for every round and reports medians |
| [bench/mlx_bench.py](../bench/mlx_bench.py) | MLX-LM baseline; renders each prompt through the chat template and stores text and ids in `bench/rendered/` |
| [bench/llama_bench.py](../bench/llama_bench.py) | llama.cpp baseline with `llama-completion`; compares the text with the MLX-LM reference |
| [bench/tern_bench.py](../bench/tern_bench.py) | tern; compares the generated ids with the MLX-LM reference token by token |
| [bench/draft_accept.py](../bench/draft_accept.py) | Offline acceptance of a draft model against the reference tokens, and a simulated decode speed |

The single-engine scripts share `--runs` (default 5), `--max-tokens` (default 200), `--prompts`
and `--out`. `compare.py` takes `--rounds` (default 3), `--max-tokens`, `--prompts` and `--out`.
`tern_bench.py` also takes `--bin`, `--model`, `--label` and trailing arguments that are passed
on to `tern gen`.

What has to be present outside the repository:

- `models/bonsai27b.tern`, converted as above.
- The MLX model directory, for `mlx_bench.py`.
- The [PrismML fork of llama.cpp](https://github.com/PrismML-Eng/llama.cpp) built in
  `third_party/llama.cpp-prism`, and the PQ2_0 GGUF from
  [prism-ml/Ternary-Bonsai-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf) as
  `models/Ternary-Bonsai-27B-PQ2_0.gguf`.

`mlx_bench.py` run without `--out` rewrites the reference file `bench/results/mlx.json`.

> [!warning]
> Runs taken minutes apart are not comparable when the machine is busy: all engines slow down
> together. Use the interleaved `compare.py` and read the conditions section of [[REPORT]].
