---
title: The .tern file format
tags:
  - tern
  - reference
---

# The .tern file format

A `.tern` file holds the weights of one model. [tools/convert.py](../tools/convert.py) writes it
through [tools/tern_format.py](../tools/tern_format.py), and `File.open_` in
[src/model.zig](../src/model.zig) maps it. There are two versions; the reader opens both. The
converter writes version 1 unless it is called with `--format 2`.

All numbers are little-endian. The page size is 16384 bytes.

## Version 1

| Bytes | Content |
| --- | --- |
| 0 to 7 | `TERN0001` |
| 8 to 11 | Number of entries, `u32` |
| 12 to 15 | Page size, `u32` |
| From 16 | The entries, 80 bytes each |

| Entry byte | Field |
| --- | --- |
| 0 | Name, 48 bytes filled up with zeros |
| 48 | Offset in the file, `u64` |
| 56 | Length in bytes, `u64` |
| 64 | Rows, `u32` |
| 68 | Columns, `u32` |
| 72 | Data type, `u32` |
| 76 | Zero, `u32` |

Every tensor starts on a page, and the tensors are stored in execution order. Two entries may name
the same bytes (tied embeddings).

## Version 2

The magic is `TERN0002`. An entry has 88 bytes: version 2 uses the last field of version 1 and
adds one.

| Entry byte | Field |
| --- | --- |
| 76 | Number of experts, `u32`; 0 for a tensor without experts |
| 80 | Stride in bytes, `u64` |

After the entries come a `u64` length and the [model description](#model-description) as JSON.
Then come the fixed tensors, each on its own page, and after them the expert slabs. So the fixed
part is one contiguous range.

### Expert slabs

A slab holds everything one expert of one layer needs: the gate and up weights, their scales (and
biases), the down weights and their scales. The parts follow each other, each on a multiple of 16
bytes, and the slab is filled up to a whole number of pages. All slabs of a layer have the same
size and are adjacent, so a layer is one range too.

One entry describes a part for all experts of a layer. Its offset, length, rows and columns are
those of expert 0, and the part of expert `e` starts at `offset + e * stride`
(`Tensor.expertOffset`). The stride is the size of a slab. The reader refuses an entry whose stride
is not a multiple of the page size, whose part is longer than the stride or whose last expert ends
after the file.

### Model description

| Field | Content |
| --- | --- |
| `architecture` | Name of the architecture |
| `hidden`, `inter`, `vocab` | Sizes of the hidden state, of the dense MLP and of the vocabulary |
| `layers` | One object for each layer: `kind` is `linear_attention`, `full_attention` or `sliding_attention`, and `moe` is true for a layer with experts |
| `moe` | Optional: `experts`, `top_k` and `inter`, the intermediate size of one expert |
| `loop` | Optional: layers `start` to `end` (exclusive) run `count` times |
| `sliding_window` | Optional: tokens a `sliding_attention` layer looks back |
| `attn_softcap`, `final_softcap` | Optional limits of the attention scores and of the logits |
| `eos_tokens` | Token ids that end the text |

`File.shape` parses it into `Shape`. Fields that the reader does not know are ignored. The engine
does not use the description yet: it takes its shapes from `cfg` and `cfg_draft`.

## Data types

| Number | Name | Content |
| --- | --- | --- |
| 0 | `u32` | 32-bit words, also the packed 2-bit and 4-bit weights of today's models |
| 1 | `f16` | Half floats |
| 2 | `f32` | 32-bit floats |
| 3 | `affine4_g32` | MLX 4-bit affine words with one scale and bias for 32 weights |
| 4 | `affine4_g64` | The same for 64 weights |
| 5 | `q8_0` | GGUF `Q8_0` blocks |
| 6 | `q4_k` | GGUF `Q4_K` blocks |
| 7 | `q6_k` | GGUF `Q6_K` blocks |
| 8 | `iq2_xxs` | GGUF `IQ2_XXS` blocks |
| 9 | `q2_0_g64` | `Q2_0` blocks of 64 weights |

Numbers 5 to 9 keep the blocks of the source file byte for byte. Numbers 3 to 9 are reserved: no
kernel reads them yet and the converter does not write them. The reader refuses a number that is
not in this table.
